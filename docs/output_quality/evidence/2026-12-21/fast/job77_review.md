# Job 77 review: APPROVE WITH CONDITIONS

Diff d28f029f..fe8f87a3, checked alone and merged with slim/build-kdfkfd at 7c5f89a6 (scratch export, no worktree changed).
Lines: `t2pw_slim/` +33 -3 (chebi_pick.py 124, annotate.py 42), `tests/` +28 -0, ERRORS +1. No names or ids added.

## Conditions before merge
1. **Medium. New ids let currency in as main compounds.** `lookup/kegg_link.py:73` and `lookup/kegg_cpd.py:25` call
   `is_currency(c.name)` by name only. "ATP(4-)", "ADP(3-)", "adenosine 5'-monophosphate(2-)", "NAD(1-)" fail that test. They
   were harmless while they had no KEGG id. Now they are joined and used to choose modules (6 rows get at least one).
   Case: dev24/112 gets R00122, R00183 and R00188 (ADP to AMP, AMP to adenosine, PAP to AMP): 3 of the 11 dashed extras.
   M00049 (adenine nucleotides) becomes a candidate module in dev24/112 and fresh24/211, M00532 in s_carnitine.
   Fix: `is_currency(c.name, kegg=c.kegg)` on both lines. Tested on the 10 rows concerned: exactly those 3 picks go, no other
   pick changes, M00049 is no longer a candidate. 397 unit tests pass. "hydrogenphosphate" still slips through.
2. **Merge.** Only `slim/ERRORS.md` conflicts: keep both sides, A58 before A59. The code merges clean.

## Low, optional
3. `lookup/chebi_pick.py:113`: `- {n}` ignores a KEGG id on the compound's own ChEBI entry, though the docstring says there is
   none. Case: ammonium (CHEBI:28938, own C01342) with no id set would get ammonia's C00014. In `annotate` this needs a ChEBI
   failure between name and record, so no saved row shows it. Fix: `| {n}` for `- {n}`. Tested: it then gets none.
4. One relative ChEBI cannot serve drops the new ids of the whole run (all or nothing), with one warn note. Safe. That note
   calls "kegg_by_family" a database. No change needed.

## The five questions
1. **Wrong compound?** No. All 70 names (64 id pairs) checked against cached KEGG and ChEBI records: heavy atoms agree in all;
   stereo agrees by InChIKey in 57; the other 7 (5 lipid classes, nitrate, dehydroascorbate) read by hand, right.
   Wider test on all 5625 cached ChEBI records: 611 would get an id, 570 with the same InChIKey, 41 read by hand. No ring for
   open form. Three doubtful, none among the 70: isothiocyanic acid to thiocyanate, sulfonate to sulfite, and CHEBI:143890 to
   C01233 (glycerophosphoethanolamine), where the two ChEBI records differ in stereo. Rare; no rule needed.
2. **R03026** (dev24/104, human): right. Mitochondrial beta-oxidation hydration, S form, human genes, belongs to the pathway.
   Under the new target it counts; the scorer's "extra" is PathBank's direction. **R03596** (fresh24/217, E. coli): backwards,
   dashed, not in SBML. `connect` keeps KEGG's written direction and marks it "only possible"; `orient` skips such steps on
   purpose. Not this job's fault: the id only made the join visible. Turning joins is a separate job.
3. **Shared ids:** none new in any row. A taken id, or one wanted twice, is not given, so existing doubles (NADH and NADH(2-))
   stay as before: not merged, still two nodes. Job 78's orient and one_way give the same result with and without the new ids
   on all 37 rows that have some (438 steps judged, 10 mirrored).
4. **Requests:** extra ChEBI records per run: median 1, mean 2.3, most 37 (dev24/112), at 0.34 s each. Disk cached.
   ChEBI down: nothing is set, one note, the run goes on.
5. **Size:** nothing worth deleting.

## Numbers
- Unit tests on the merged tree: 397 passed, 0 survivors.
- From the coder's saved replay output, not rerun by me: solid 863/1022 to 864/1022 found/extra, no solid step lost or turned.
- My labels, 16 dashed steps added. Right: R01975, R09365, R03351, R01117, R03361, R02239. Real but side or off route: R01660,
  R03332, R10952, R00258. Doubtful in human: R04931, R04941. Wrong here: R03596. Condition 1 removes 3 more.
- With job 81: ids it sets come first and are never overwritten. A full merged replay without keys ran on 3 of 22 rows only
  (the rest needed a model reply that is not cached). dev24/104 gives the same two steps, no id changed.

Nothing here needs the product owner. Scripts and output: `C:/t/slimfetch/j77rev/s/`.
