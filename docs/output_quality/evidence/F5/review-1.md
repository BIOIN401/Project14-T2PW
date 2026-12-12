```
VERDICT: CHANGES
Reviewed: oq/F5-no-id-flag 7333dfc6..44cf0902 (code f0a699de)
```

The target number holds: 23 of 23 flagged in the drawing and in the SBML on the four oq-wA2 payloads, counted with my own script
(17 different molecules + 6 proteins; not the worker's counter). The "0 false flags" half does not hold: one false flag in the SBML
of biotin, and two in the drawings of the nine older pathways.

## Findings (most severe first)

1. **[blocking] src/t2pw/clean_model/export/sbml.py:707** (`or e.kind == "undeclared"`): a false flag on a target pathway, and the drawing and
   the SBML disagree. An undeclared SBML species is a name with no row *of that exact name*; it can still be a synonym of a declared row.
   Failure: biotin, species `dethibiotin` is written with `t2pw:noDatabaseId` "no database record identifies it". The payload row
   `dethiobiotin` lists `dethibiotin` as an alias and has CHEBI:42280; the drawing resolves the alias and draws that molecule with no mark.
   The base tree does not write this flag. The comment "an undeclared name has no row, so no id either" is wrong. Both undeclared species
   on the 13 payloads (biotin's two) are such aliases.
   The worker's counter cannot see it: F2 folds `dethibiotin` and `dethiobiotin` into one element and `flagged_sbml` is `all(...)` over its
   species (F2 source_count.py:593), so one wrong flag next to a right non-flag reads as "not flagged".
   Fix: remove the clause, or give the species the flag of the row its alias names. Check: biotin `dethibiotin` has no `noDatabaseId`.

2. **[blocking] src/t2pw/vision/drawing_model.py:227-234 and :276 (`absorb`)**, reached by the new compound flag: a drawn node keeps the flag of
   the first row only, also when a row folded into it has the id. Failure on real payloads:
   - menaquinone: node `DMK` (= demethylmenaquinone, CHEBI:48455, its own hover text says so) wears "!"; the SBML writes the ChEBI id on
     species `demethylmenaquinone`.
   - lipid-a: node `2,3-diacylglucosamine-1-phosphate` (merged with the row that has CHEBI:16942) wears "!".
   - synthetic: two rows `C`, the first with no id and the second with CHEBI:15378, flagged in the drawing AND in the SBML; the same for a
     protein whose UniProt id is on the second row only. The reverse order is right.
   `selfcheck.check_marks` compares the mark with the same wrong record, so it says ok. The RESULT doc names only the same-name case, as an
   open question; the synonym merge is not mentioned and it happens on real data.
   Fix: decide the flag per drawn molecule, once, for both outputs. The report of `drawing_model.from_payload` already has the groups
   (`merged_named_rows`, `merged_by_id`, `merged_by_synonym`, with pointers): when any row of a group has the id, no row of it is flagged.
   Tests: the same-name pair in both orders (compound and protein) and a synonym pair, in both outputs.

3. **[blocking] render.py:3225 (hover), render.py:3505 (legend), sbml.py:708 (text)**: the sentence "the paper names it and no database record identifies
   it" was true for the OQ-20 proteins and is false for most molecules it is now printed on.
   - 5 of the 17 flagged molecules carry an external id in the same SBML species: artemisinic acid (KEGG C20309), artemisinic aldehyde
     (C20308), dihydroartemisinic aldehyde (C20325), M4 and hydrogen carbonate (PubChem). Also Kdo-lipid A and (p)ppGpp in lipid-a.
   - 11 of the 17 are identified, with a ChEBI id, by the Rhea record of their own step (spermine: RHEA:19973, CHEBI:45725; Pi: CHEBI:43474;
     CoA: CHEBI:57287).
   - urea_cycle draws `Pi` with both marks: the node says "added from Rhea (RHEA:16169), not stated in the paper" and the "!" beside it says
     "the paper names it and no database record identifies it".
   Fix: the label stays "no database id"; the explanation must say only what was tested, for example "no database id: no ChEBI id (molecule)
   or UniProt id (protein) on record". Three strings, the selfcheck legend key still matches, F2's NO_ID_FLAG pattern still matches.

4. **[should-fix] src/t2pw/vision/generate.py:247-254**: the docstring says the id is "read the way the SBML reads it"; it is not. `_Ids.add` also applies the
   VIS-17 guard. Failure: lipid-a `UMP` has chebi_id 17277, which the guard refuses as another compound's id: the SBML writes no identifier at
   all, and neither output flags it. The only such row in 13 payloads. Also, the SBML never reads an id that is only in `mapped_ids.chebi` /
   `mapped_ids.uniprot`: no id written and no flag (none in real data; the new test's own rows B and BioF are this case).
   Fix: ask `compound_id_guard(row).drops("chebi", v)` as well, or correct the docstring and record the gap.

5. **[should-fix] src/t2pw/vision/generate.py:256**: proteins use `has_protein_external_identity`: any non-empty text, or a DrugBank id alone, counts. The
   requirement is "every protein without a UniProt id". Synthetic `uniprot: "n/a"`, `uniprot: "Unknown"` and DrugBank-only are not flagged in
   either output. No real row in the 13 payloads is affected. Fix: `IDTYPES["uniprot"]`, as was done for ChEBI.

6. **[should-fix, boundary] src/t2pw/clean_model/builder.py, src/t2pw/clean_model/export/sbml.py** are outside the stated boundary (`src/t2pw/vision/` only). The SBML
   writer lives there, so the builder line is needed for the requirement and I do not reject for it; the orchestrator has to accept it. The
   RESULT doc does not say the boundary was crossed. The sbml.py line is finding 1.

7. **[nit] render.py:3224**: on the narrow `Pi` node, where "!" sits left of "+", the disc covers the top 2 px of the label (3 nodes, urea_cycle).
   Readable. The only overlap with any text on the 13 drawings, measured in the browser.

8. **[nit] selfcheck.py:281**: accidental whitespace change (`leg =" "`).

## F2's reader (the worker's remark): confirmed, and it breaks more than A3

`src/t2pw/vision/checks/source_count.py:364-368` on oq/F2-source-count, `_node_name`: it takes the whole `<title>` as the name. Since OQ-60 a title can have more
lines (`ADH1\ndatabase name: ...`, `Pi\nadded from Rhea ...`, `AaDHAADH\ninferred: ...`), and the `[class]` is no longer always at the end. Run on
this branch's four drawings (auto style) and SBML:

| | F2 as committed | first title line only |
|---|---|---|
| items with no id | 92 | 23 |
| phantom "undeclared" items | 69 | 0 |
| targets flagged in the drawing | 21 of 23 (2 read as "not drawn") | 23 of 23 |
| unsourced count (A2), run without the paper text | 152 | 83 |

So it is a bug in F2, not in F5. A3 can never reach its target with it, and A2 is inflated by the same 69 items. oq-wA2 was drawn before OQ-60, so
F2's committed baseline does not show it. Fix in F2: read the name from the first line, and the class from the `[...]` that ends any line. Second F2
defect: `all(...)` at :593 hides a false flag on one of several species (finding 1); count false flags per species.

## Checked and found sound
- 23 of 23 in both outputs; no row-level false flag on the 13 payloads (my own id rule against the field); all 13 drew and exported.
- PWML: nothing under `src/t2pw/pwml/` edited; I re-ran the export on base and head: irinotecan, urea_cycle and artemisinin byte-identical, biotin refused
  with the same message on both. The field is set on the `_kept` copy only.
- Malformed, blank and zero ChEBI values are "no id". `legacy_id_unverified` rows that have a ChEBI are not flagged, and the SBML writes that id as
  isRelatedTo: consistent with each other.
- Complexes are not flagged. In the four study payloads every complex has one component, with a UniProt id.
- Nucleic acids: the rule is unchanged; their existing flag now shows in the drawing (chlorophyll, enterobactin, lipid-a, ent-item6).
- The mark: rendered and looked at (artemisinin, menaquinone, a urea_cycle crop). Clear at the corner of the shape, the legend line appears only when used, the
  colours are theme variables that have dark values.
- The coenzyme-a selfcheck failure (one protein drawn as a complex) is the same on the base tree: not from this branch.
- Tests: by reading, the main test and the malformed-value test fail without the change; the other two are guards. No existing test edited, no golden-seam
  file, no new dependency, no network, no LLM call, no cache file.

## Not checked
- (Focused tests were run; see the last line of this file.)
- SMOKE and the golden-seam suites (the merge run's job). The bands, cell and spine styles and the HTML page were not looked at. Dark theme not rendered.
- The nine older payloads were run without their Stage-0 context, so their kept rows can differ slightly from a live run.

## Beside the task
- 11 of the 23 targets could get their ChEBI id from the Rhea record already attached to their step. That would remove the flag honestly instead of
  labelling it. Worth its own task.
- I had read the RESULT doc before I finished my own view (it was in the same command as a folder listing). Every number above is from my own runs.

Scripts and logs: `C:/t/vis-runs/scratch/oq/review-F5/` (check.py, probe.py, f2.py, rhea.py, shot.py, pwml.sh, tests.sh).

Focused tests: 86 passed, 0 failed, 0 survivors (my own queued run on 44cf0902: F5, OQ-60, OQ-70, test_vision_generate, test_vision_payload).
