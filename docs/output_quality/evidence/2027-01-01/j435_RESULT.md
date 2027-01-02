# Job 435: can any source fill the breaks left by a dashed step? (count only)

## Answer
46 breaks (45 dashed-step breaks of B2 in b1 9, b2 7, w1 15, w2 14, plus the w2 530 no-step break). Label A 5, B 21, C 2, D 14, E 4.
Build mark (A at least 10 of 46, E 0 among them): NOT met. A is 5 (E among them 0). Do not build.
Only 2 of the 5 A breaks (JA, b1 and b2) need a live search at all (Rhea by the enzyme's UniProt accession). The other 3 already hold their
record in the file (VTE3 dashed by scope; SUR1 dashed by kegg.py), so a "final search" closes 2 of 46.

Label meaning (fixed by me before counting, from the brief): A = a database record matches the step and today's backing (tests/set/backed.py species_part)
passes for this organism; B = a record matches but species evidence fails or cannot be made (gene check fails, or no full EC and no accession of the
species); C = record and species evidence both present, another rule rejects it; D = no record found matching the step; E = step wrong, reversed,
or from another pathway or organism (AI reading of mine, no paper read).

## Dashing rules (first rule that set `possible`; read from status, scoped, unconfirmed, why, evidence notes in each pathway.json)
| rule | code | breaks | idx (in dump.txt) |
|---|---|---|---|
| KEGG module step the organism has no gene for (note "has no gene for it, so it is only possible") | lookup/kegg.py:307-312, status set 359 | 17 | 1,6,7,8,10,13,14,15,17,18,19,20,28,32,33,34,41 |
| KEGG map step not "sure" (no gene, partial EC, map not the pathway's own, no EC) | lookup/kegg.py:311 (sure) and 359; loop copy llm/agent_tools.py:120-125 | 8 | 0,5,9,12,21,27,35,40 |
| paper-only step with no database record and no Rhea match | build/scope.py:235-242 dash_unconfirmed | 16 | 2,4,11,16,22,23,24,25,26,30,36,37,38,39,43,44 |
| database join of two compounds the pathway already has | lookup/kegg_link.py:28 JOIN, read by build/scope.py:325 raise_joins | 2 | 29,42 |
| no chain of main compounds to the subject (step had a Rhea record and a UniProt gene) | build/scope.py:215-216 mark | 1 | 3 |
| the paper itself calls it possible | build/merge.py:150 | 1 | 31 |
Also: lookup/rhea.py:334 (`if r.status == "possible" or r.rhea ...: continue`) never asks Rhea about a step already dashed, so the 25 KEGG-dashed steps
got no Rhea question in the run. The live question here is the one that rule skips.

## Per break (idx, run, row, step, molecules, label, why)
A:
- 1 b1 501 r13, 10 b2 501 r5: (9S,13S,15Z)-12-oxo-10,11-dihydrophyto-15-enoate -> OPC8-CoA. Rhea RHEA:54888 fits (found by uniprot:Q84P21, taxon 3702 = the run's). EC 6.2.1.- is not full, so species by the enzyme's UniProt entry. Right (OPC-8:0 CoA ligase). Dashed at kegg.py (module, partial EC).
- 3 b1 503 r35: MPBQ -> DMPBQ. Rhea 37979 fits by uniprot, EC and chebi pair; Q9LY74 of 3702. Already in the file; dashed by scope (two names of one molecule leave it with no link).
- 18 w1 527 r9, 32 w2 527 r12: Cys-Gly conjugate -> indolylmethylthiohydroximate. KEGG R13766 in file; enzyme SUR1 Q9SIV0 of 3702; partial EC so species by UniProt entry. No Rhea record (n=0). Whether the step as KEGG writes it (Cys-Gly, not Cys) is the one SUR1 acts on I did not check (AI look).
B (record found, no species evidence): 0,9 (EC 2.4.1.81, ath no gene; also written glucoside -> aglycone, against the KEGG arrow), 28,41 (EC 2.2.1.3, Rhea 24264 fits, mex no gene; the XuMP route is not the serine-cycle organism's), 5,12 (R10480 no EC, no enzyme), 6,7,8,13,14,15 (prodigiosin pig steps, EC x.x.x.-, enzyme has no accession), 17 (EC 1.14.-.-, no accession), 19,20,21,33,34,35 (EC 4.4.1.-, no accession; 21 and 35 run the lyase step backwards or forwards, not checked), 27,40 (mtu, EC 2.3.1.-, no accession; idx 27 reads very-long-chain acyl-CoA -> malonyl-CoA, odd, AI look). 4 of the 21 (0,9,28,41) have a full EC and a gene check that fails: no search closes them. The other 17 lack a species accession; a UniProt lookup of the named enzyme might, I did not ask UniProt.
C: 29 (w1 547 r24) and 42 (w2 547 r24): KEGG R09099 + Rhea 47104 (chebi pair) + mex gene Mext_3171 and enzyme A9VYW6; rejected by the join rule (raise_joins: not raised). The step is right in M. extorquens by the record. Note A9VYW6 is taxon 419610, not 408, so backed.py's own accession test would not count it; the KEGG gene does.
D (no record matches): 4 sepiapterin -> BH4 (two steps lumped; Reactome R-HSA-1475414 is PTHP -> BH4, another step), 11 GTP -> BH4 (three steps lumped), 16 6-deoxoTE -> 6-deoxoCT (skips typhasterol), 22 cycloartenol -> obtusifoliol (EC is the last step only; Rhea 22800 is cycloeucalenol -> obtusifoliol), 23 and 37 cycloartenol -> sitosterol (lump, no enzyme), 25 ceramide -> sphingosine (Rhea 24 records, none fits by ids; ceramide is a class), 26 and 39 VioE step (Rhea 2 records, none fits; enzyme taxon 243365 not 536), 30 and 43 L-lactate -> 2-phospho-L-lactate (Rhea 2 records, none fits), 31 22-hydroxy-24-MCHR -> 6-deoxoDS (no EC, Rhea not asked), 38 ceramides -> SM (abbreviation and class), 44 palmitoyl-CoA -> sphinganine (two steps lumped; Rhea 14761 is the first only).
E: 2 tocopherol -> PDP (enzyme homogentisate phytyltransferase uses PDP as input; the step as written does not fit), 24 isoliquiritigenin -> p-coumaroylcyclohexantrione (chalcone reductase is a legume enzyme, Arabidopsis run), 36 stigmasterol -> campesterol (not a biosynthetic step), w2 530 no-step break.
w2 530 no-step: the two pieces are {Liquiritigenin, isoliquiritigenin} and the naringenin/THC chain. The only link would be chalcone reductase and isoflavone legume branch, not an Arabidopsis route, and the run has 11 dashed paper steps of that branch. No database answer closes it; label E.

## Requests
77 live requests by cache-file count (Rhea 61 or so and Reactome / Plant Reactome search the rest; cap 300, no refusal, no 429). KEGG: 0 requests, nothing read from KEGG's cache either (notes in pathway.json only). No model call.
Reactome/Plant Reactome search was by the run's molecule names: abbreviations (BH(4), SM, PDP, 6-deoxoCT) and long names find nothing by that query. Plant Reactome found no reaction for any of the 20 Arabidopsis breaks; Reactome found one, for a different step (PTHP).

## Not done
UniProt not asked for the 17 B breaks that lack a species accession. KEGG gene-by-compound (by_compounds) not run (no KEGG). No paper read; E labels are my AI reading. Reactome pathway frames not re-run. The Rhea orient matcher was used as the pipeline uses it, so a fit can fail on class compounds (ceramide) or odd ChEBI forms.

## Scripts (all in C:/t/slimfetch/j435/, run through bounded_run.py with FINAL SURVIVING COUNT 0)
dump435.py (dump.txt, breaks435.json), live435.py (live435.json, logs/live.log, cache/), p530.py, enz435.py, view435.py (read-only print, run without the wrapper).

## Fewest lines if it had passed (not built)
rhea.py:334 skip lifted for a dashed step whose only dasher is a KEGG module or map "no gene" note and whose enzyme has a species accession, then raise it when the fit is unique: about +6 in lookup/rhea.py and +4 in build/scope.py. It would close idx 1 and 10 only; 3, 18, 32 need a rule change (scope link, kegg.py partial EC), not a search.
