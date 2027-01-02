# Job 441 part C review (575671cd on 1086a733)

Reviewer: the same Opus reviewer as parts A and B; did not write the code. Worktree C:/t/slimfetch/wtt152, read only.
Files of this review: C:/t/slimfetch/j441rev/ (ecname.py, ec_O.tsv, ec_C.tsv, names_scan.py, names_scan.txt,
names_coder.py run, newC.tsv, edge.py, unitC.json).

## Verdict: APPROVE (one optional one-word fix)

Both faults are fixed in general code, all five pass marks are met, and checks beyond the coder's rows found no wrong
accession, no lost accession and no wrong rename.

## Diff

- proteins.py `_fits` +3: a protein whose name is an EC string (the `EC_NAME` from part A; `long_name` is None for it)
  fits an entry only when the entry holds every full EC of the protein. Callers: the gene route (proteins.py:180, via
  the gene symbol) and the short-name branch of the name route (:195). Both already require a single hit in the
  organism's taxon, so the EC check only replaces the 0.5 digit fit the base used.
- enzyme_names.py `wanted` +3 -1: judges the "KEGG title" rule on evidence other than UniProt, and allows several ECs
  when a UniProt match is present (then `p.ec[0]` is KEGG's number, because `_apply_entry` only appends).
- tests +22 (two tests on literal inputs). Whole job vs base 3c455e84: t2pw_slim +47 -4 (proteins.py 230 lines,
  enzyme_names.py 73, rhea_ec.py 97), tests +47 -0. No env read, no t2pw import, no mocks. The first new test uses
  the 552 literals (P39639, BSU37730, 5.3.3.19) as test data; the code has no id in it. Note only.

## Fault 1: accessions (ecname.py, my own replay)

Every protein named "EC x" at lookup time, rebuilt from the ENZYME evidence of a bare rename, across every saved run
under C:/t/r4/out (not only j450's pairs): 1,090 distinct cases, base code vs part C code.
- Lost 0; changed 0. Accessions: base 89, part C 364.
- 552 p20 (gemma@aw1, BSU37730, 5.3.3.19): base P39639, part C P39639 via "gene symbol in organism". Pass mark met.
- The 275 gains: 174 through the EC route (part A behaviour) and 101 through the gene route with the new EC fit.
  10 gene-route gains read live, all right, gene locus and EC both in the record: P39640 bacC BSU37720, O34363 yobN
  BSU19020, Q9CA67 CHLP At1g74470, G3XD53 PA2321 (unreviewed), Q9HZ46 glk PA3193, A0R0W1 MSMEG_4527 (unreviewed),
  Q9S818 F3H At3g51240, Q03266 ABZ2 YMR289W, Q9ZVI9 PECT1 At2g38670, P39639 bacB BSU37730.
- Part B replay (rp.py, the 4 runs) rerun on part C: newC.tsv is byte-identical to newB.tsv. So the 195 gains and the
  trust counts (0 and 0) are unchanged. Pass mark met.

## Fault 2: names

- The coder's names.py, rerun by me: part C 49 of 49 renamed, still long 0, over 2; base rule 0 of 49. Pass mark met.
- Wider check (names_scan.py): old vs new `wanted` on all 40,720 proteins of every saved run, pre-rename state rebuilt.
  270 protein rows (61 distinct) differ, every one from "keep" to "rename", none the other way. All 61 carry KEGG
  reaction evidence plus a UniProt match.
- Multi-EC cases, where `p.ec[0]` is the number used, checked against ENZYME records read live: 6.2.1.30
  (phenylacetate--CoA ligase, 514 p37/p48), 2.1.1.42 (flavone 3'-O-methyltransferase, 412 p28), 1.3.1.22
  (3-oxo-5alpha-steroid 4-dehydrogenase (NADP+), 526 p32/p33), 2.5.1.22 (spermine synthase, 538 p24), 6.3.2.34
  (coenzyme F420-1:gamma-L-glutamate ligase, 548 p10), 1.14.14.19 (steroid 17alpha-monooxygenase, 511 p4). Each record's
  reaction matches the KEGG title's substrates. Singles 2.1.1.258 (543 p8) and 2.6.1.44 (205 p60) also match.
- The two over-renames the coder named (514 p48, 543 p8) are right by those records. They differ from base only
  because base refused any title with UniProt evidence.

## Note (not blocking): one latent wrong rename

enzyme_names.py:50: with no evidence other than UniProt, `named_by` is empty and `all(...)` over it is True. A protein
whose only evidence is a UniProt match and whose name holds a colon is now renamed to its first EC's name. Run
(edge.py): "NADH:ubiquinone oxidoreductase subunit A", EC 7.1.1.2, one UniProt evidence -> part C ('7.1.1.2', False),
base ('', False). It occurs 0 times in the 40,720 saved proteins. Smallest fix: `title = (named_by and ":" in p.name ...`.
A protein with no evidence at all behaves as in base.

## Pass marks (part C, fixed before the result)

1. P39639 kept on 552, 0 accessions lost against base: met (my replay covers all saved runs, not only j450's pairs).
2. 0 of the 49 keep the systematic title: met.
3. 195 gains and trust 0/0 unchanged: met (newC = newB byte for byte).
4. Unit tests: 825 passed, 0 surviving processes (bounded wrapper, basetemp j441rev/utC).
5. No file over 400 lines: met.

## What the report left out

- 101 extra gene-route gains beyond the one 552 case (right in a sample of 10). "Only one case for fault 1" undersells
  the change.
- The UniProt-only edge above.

## Not checked

- No pipeline pair (the main session runs them on the merged set). The replay rebuilds names from ENZYME evidence and
  keeps the saved gene and EC lists, which can come from a saved entry.
- KEGG SYSNAME fields were not read (no KEGG requests); titles were matched against ENZYME reactions instead.
