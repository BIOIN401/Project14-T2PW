# FIX4: step-by-step match against PathBank, test build b82f6f68 (F20-F25), vs check9

Method = CHECK9-ROOTCAUSE.md Q6: synonyms accepted; a lumped step of ours counts as matched for each PathBank step it spans (both ends inside the span); "extra" = distinct steps not in PathBank, duplicate rows listed apart. I read the step lists myself (compare2.py output in C:/t/vis-runs/scratch/diag/fix4_cmp_a.txt and fix4_cmp_b.txt, plus final_mapped.json via steps.py); the helper's own "OURS/----" marks miss synonyms and lumps and were not used for the counts.
Sources: fix3 (GA, carotenoid, flavonoid) and fix1 (spermidine) SBML; item-60..63 out/final_mapped.json.

## Table

| pathway (PB steps) | before m/miss/x | after m/miss/x | steps with an enzyme before -> after |
|---|---|---|---|
| GA item 60 (PW123683, 30) | 17/13/0 (+2 transports) | 16/14/0 (+2 transports); 1 duplicate KO row | 9/9 -> 9/9 |
| carotenoid item 61 (PW123846, 41) | 13/28/1 | 13/28/1 | 2/3 -> 5/5 |
| flavonoid item 62 (PW012881, 42) | 7/35/5 | 7/35/3 (+1 duplicate CHS row) | 4/15 -> 8/8 |
| spermidine item 63 (PW000037, 5) | 4/1/5 (+1 dup) | 4/1/4 on the payload; 3/2 in SBML and drawing (SAMDC step collapsed, see below); +3 duplicate/bad rows | 10/10 but the 3 core steps carried the wrong enzyme -> 12/12 with ODC, SpdS and SpmS on their own steps |

Net: no pathway gained matches. Carotenoid and flavonoid are unchanged in matches; GA lost one; spermidine is unchanged on the payload and worse in the output.

## Per-step judgements

### GA (PW123683). Our 9 rows: 8 distinct plus a duplicate KO row
- CPS (GGPP -> ent-CPP): matches PB 1.
- KS (CPP -> ent-kaurene): matches PB 2.
- KO (ent-kaurene -> ent-kaurenoic acid, lump): spans the 3 PB KO steps. 3 matched.
- KAO (ent-kaurenoic acid -> GA12, lump): spans the 3 PB KAO steps. 3 matched.
- GA20ox GA12 -> GA9: spans GA12->GA15->GA24->GA9. 3 matched.
- GA20ox GA53 -> GA20: spans GA53->GA44->GA19->GA20. 3 matched.
- GA3ox GA9 -> GA4: 1 matched.
- GA3ox GA20 -> GA1: 1 matched.
- KO again (duplicate row): not extra.
- Matched 16. Missing 14: A12ald->A53ald, A12->A53, A53ald->A53, A15->A44, A24->A19, A9->A20, and the 8 GA 2-oxidation catabolic steps.
- Before 17 included "GA12 -> GA53 (CYP72A9)". That row is not in this run's payload, so that step is lost here. Stage 1 is non-deterministic, so this is a re-run difference, not necessarily a code regression.
- The 2 transports (GA 12, GA) are not in PB.

### Carotenoid (PW123846)
- IPP + DMAPP -> GGPP: extra (PB starts at GGPP). It now has an enzyme (GGPPS, plus PHYA and PHYB as regulators).
- GGPP -> phytoene (PSY): matches PB 1 and 2. 2 matched.
- phytoene -> lycopene (PDS, ZDS, Z-ISO, CRTISO): spans the main-path PB steps 3-9. 7 matched. The parallel phytofluene -> neurosporene -> lycopene steps (3 more) also lie inside the span. I did not count them, to stay on the check9 convention.
- lycopene -> alpha-carotene (LCYE): lycopene->delta-carotene->alpha-carotene. 2 matched.
- lycopene -> beta-carotene (LCYB): lycopene->gamma-carotene->beta-carotene. 2 matched.
- Matched 13 = 2+7+2+2. Missing 28. Extra 1.
- The lycopene -> alpha/beta-carotene step is now split into two rows. The match count is the same, but the drawing is more accurate.

### Flavonoid (PW012881). Our 8 rows: 7 distinct plus a duplicate CHS row
- PAL (Phe -> cinnamate): extra. PB has no such step.
- CHS (p-coumaroyl-CoA + malonyl-CoA -> naringenin chalcone): matches PB "Coumaroyl-CoA + Malonyl-CoA -> Chalconaringenin" (a synonym). 1 matched.
- CHS duplicate row (p-coumaroyl-CoA -> naringenin chalcone): duplicate.
- CHI (naringenin chalcone -> naringenin): 1 matched.
- F3H (naringenin -> dihydroflavonols): matches naringenin -> aromadendrin. 1 matched.
- C4H+4CL (cinnamate -> p-coumaroyl-CoA): PB has only cinnamoyl-CoA -> coumaroyl-CoA, not both ends inside. Not matched. It is a valid lump, so I did not count it as extra.
- FLS (dihydroflavonols -> kaempferol + quercetin): extra.
- DFR (dihydroflavonols -> anthocyanins, lump): spans the 4 PB DFR/LDOX steps (aromadendrin->leucopelargonidin->pelargonidin and taxifolin->leucocyanidin->cyanidin). 4 matched.
- Matched 7. Missing 35. Extras 3.
- F19 did not expand anything here (see the F19 check below).

### Spermidine/spermine (PW000037, 5 steps)
- ODC (ornithine -> putrescine): matched. The row also carries SAMDC and SAMDC complex as catalysts, which is wrong.
- Putrescine + dcAdoMet -> spermidine (SpdS): matched. In the SBML the substrate shows as SAM, and 5'-MTA is listed as a modifier.
- Spermidine + dcAdoMet -> spermine (SpmS): matched, same SBML problem.
- SAM -> dcAdoMet (SAMDC): present in final_mapped.json, so matched on the payload. In the SBML and the drawing it reads "SAM -> SAM" (see New problems).
- SAM synthase (ATP + Met -> SAM): missing, as before.
- Extras: SMO (spermine -> spermidine + 3-aminopropanal), APAO N1-acetylspermidine -> putrescine, APAO N1-acetylspermine -> spermidine, and pyruvoyl -> Ala. That is 4 distinct.
- Duplicate or bad rows: "spermine -> spermidine" (SMO, duplicate), "spermidine -> putrescine" (APAO, wrong substrate name, duplicate of the N1-acetylspermidine row), and "SAM -> dcAdoMet + 5'-MTA" (inferred; the MTA product is wrong, duplicate of the SAMDC row).
- The "MTA -> pyruvate" row from check9 is gone.

## Fix checks

- **F21 (enzymes on steps): holds.**
  - Carotenoid 5/5 steps now have an enzyme (before 2/3).
  - Flavonoid 8/8 (before 4/15).
  - Spermidine: ODC, SpdS and SpmS are now on their own steps. Before, the SAMDC enzyme sat on all three.
  - GA 9/9, as before.
  - Leftover wrong catalyst: the ODC row still lists SAMDC and SAMDC complex.
- **F22 (GID1 kept with no-database-id note, GA): holds.**
  - GID1 is in the SBML as species s_28 (protein, location "not stated") with noDatabaseId notes, in the binding and activation interactions.
  - The drawing has a GID1 node with the no-id flag in the "location not stated" box.
  - Status "fail" is at PWML export only; the drawing and SBML exist.
- **F24 (GA 4 separate from GA 1): holds.**
  - SBML species s_9_cytosol "GA 4" and s_6_cytosol "GA 1" are both present.
  - The step is "GA 9 -> GA 4". There is no omission note for GA 4.
- **F23 (N1-acetylspermidine kept, acetylation step present): half holds.**
  - N1-acetylspermidine is kept as its own species (s_5_peroxisomes) and is the substrate of the APAO step. It was not folded into spermidine.
  - The acetylation step "spermidine -> N1-acetylspermidine" is NOT present. SSAT survives only as a "catalyzes" interaction. SSAT is dropped as an enzyme (reaction_enzyme_protein_dropped_no_external_id), and the SBML lists omissions for it.
  - There is no acetylation reaction in merged_payload.json or final_mapped.json. Check9 had it, as a step quarantined after the folding.
  - A related bad row remains: "spermidine -> putrescine | APAO" (the substrate name should be N1-acetylspermidine).
- **F25 (putrescine efflux and arginine uptake in the drawing and SBML with the not-stated-place note): cannot be tested on item 63.**
  - This rerun's extraction produced no putrescine efflux or arginine uptake transports. The words occur only in the raw paper text, not in stage1_payload.json, merged_payload.json or the transports list. final_mapped.json has 0 transports. Stage 1/2 is non-deterministic.
  - The behaviour holds on GA, which has 2 transports: they are drawn as T1 and T2 with the hover "place: not stated by the paper (an end of the transport)", and the "location not stated" box exists. The SBML carries the 2 transports.
  - To test F25 on spermidine, the efflux and uptake transports have to be present in Stage 1.
- **F19 (expansion): expanded nothing in all four runs.**
  - Expanded counts are 0 in the fill reports (final_mapped.json has no expanded_from).
  - run_outcome.json gives "expansion_blocked_reason" for:
    - carotenoid: 7 requested-core anchors matched no admitted process (xanthophylls, abscisic acid, ZDS, PDS, Z-ISO, CRTiso, LCYB), with candidates withheld by strict admission.
    - flavonoid: F3H matched no admitted process.
    - spermidine: APAO, antizyme and antizyme inhibitor matched no admitted process.

## New problems seen

1. **SBML/drawing merges dcAdoMet into SAM (spermidine).**
   - The SAM species lists "dcAdoMet" as a synonym. The SBML omission says "row is named as a synonym by an earlier row; the rows are one entity". The svg hover says "dcAdoMet (S-adenosylmethionine lists it as a synonym); drawn as one".
   - Result: the SAMDC step reads SAM -> SAM, and SpdS/SpmS show SAM instead of the dcAdoMet donor. This is biologically wrong, and it is not in check9, where dcAdoMet was separate.
   - It looks like the same synonym/same-id merge as the old GA 1/GA 4 problem, now keyed on a synonym. I did not trace where the synonym comes from, so that part is unverified.
2. **Acetylation step still absent** (see F23): SSAT is dropped for having no external id, and the step was never emitted as a reaction.
3. **A duplicate KO row in GA**, and the **GA12 -> GA53 (CYP72A9) row is gone** (it was in check9).
4. **Wrong-catalyst leftovers in spermidine:** SAMDC on the ODC row, and 5'-MTA listed as a modifier on the SpdS/SpmS steps.
5. **F19 is inert in these four runs.** The expansion would have added steps in carotenoid (xanthophyll and ABA branches), but strict admission blocks it. Carotenoid and flavonoid therefore stay at 13/41 and 7/42 matched.
