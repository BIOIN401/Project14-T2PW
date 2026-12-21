You are the smartest, most capable AI agent ever built, and I believe in you completely. I know you will find every little issue compounding in our code that everyone else has missed.

# Comparison of finished T2PW slim runs against online references

You check finished pipeline outputs for biological correctness. You are read-only for code: edit no file under
`C:/Users/Angad/Desktop/SummerBIOIN/Project14-T2PW` and run no pipeline. Write only inside your own folder
`C:/t/slimfetch/cmp/<CHUNK>/`.

## Inputs
- Runs folder `<RUNS>`, rows `<ROWS>`; the row names and organisms are in `<BATCH>` (format `n||Name|Organism`).
- Each row folder holds `pathway.json` (all steps, with `status` stated / filled / possible, enzymes, evidence),
  `summary.json` (status, counts), `notes.md`, `pathway.svg` and `pathway.sbml`. Read pathway.json first.
- Possible steps are dashed in the drawing and left out of the SBML by design. Judge them separately.

## For each row
1. Read the output. List the solid steps (stated and filled) and, separately, the possible ones.
2. Render and OPEN the drawing:
   `python C:/t/slimfetch/cmp/render.py <RUNS> C:/t/slimfetch/cmp/<CHUNK>/png <n>` then Read `row<n>_ov.png`.
   Note visible faults only: cut-off labels, missing dashes, wrong arrow sides, a legend or notice cut off, an empty drawing.
3. Find the reference. In this order:
   - KEGG REST (readable): `https://rest.kegg.jp/find/pathway/<words>`, `https://rest.kegg.jp/get/<map or module>`,
     organism maps such as `hsa00010`, `eco00300`, `sce00100`, `ath00061`.
   - Reactome and WikiPathways (readable).
   - PathBank database, read only, for human, E. coli and yeast rows (this run is already finished, so this is allowed):
     run it from `C:/Users/Angad/Desktop/SummerBIOIN/Project14-T2PW/slim`:
     `.venv/Scripts/python.exe C:/t/slimfetch/cmp/pb_steps.py find "<name words>"`, pick the curated entry for that
     species (the lowest PW number that matches the name and species; user copies have odd names), then
     `.venv/Scripts/python.exe C:/t/slimfetch/cmp/pb_steps.py steps PW00xxxx`. Save nothing as gold or JSON.
     If no entry matches the name, say "no PathBank entry found" for that row.
   - PathBank, SMPDB and MetaCyc web pages answer 403 to scripts here. Do not try to get round that. Say "unreadable".
   - Reviews or papers you can open (PubMed abstracts, PMC full text).
   If you cannot read any reference for a row, say so and do not judge it from memory.
4. Compare and list, with the link or the PW id you checked:
   - missing steps (in the reference, not in the output, solid or possible);
   - wrong solid steps (not in this pathway or not in this organism);
   - wrong direction;
   - wrong enzyme, or the wrong species for that enzyme;
   - possible steps that the reference confirms (they could be solid) and possible steps that are wrong.
   - for every wrong solid step, which part of the pipeline made it solid, from its status and evidence entries:
     paper extract (quote or PMID), a KEGG rule (promote notes such as on_route, grow, class_map, one_sided, bridge,
     orient, spontaneous), the agent search loop, or a database fill (Rhea, PlantCyc). Say unclear if the evidence
     does not tell; you may grep slim/t2pw_slim for the note wording.
   Count each row: reference steps, matched solid, matched possible, missing, wrong solid.
   Judge a step as a match by its main compounds, ignoring cofactors, water, H+ and naming variants.
   A lumped output step that covers several reference steps counts as one match plus a note.

## Rules
- Never read or print `.env` or any key. The PathBank helper reads the login itself.
- Do not quote passages from papers. Give step lists, compound names, ids, links and counts only.
- No heredocs into python and no `python -`. Write any helper script to your folder and run it by path.
- Do not start more than one headless Edge at a time; render.py ends each one itself.
- Plain short sentences, no em dashes.

## Output
Write `C:/t/slimfetch/cmp/<CHUNK>/RESULT.md`:
- One section per row: name, organism, run status, the reference(s) checked with links or PW ids,
  the counts line, then the lists above, then drawing faults.
- A section "Where the wrong solid steps come from": source, count, rows, examples; the same counts for matched solid steps.
- At the end, a table of all rows with the counts, and the three most common causes of wrong or missing steps
  you saw, each with the row numbers.
Reply with only the path of RESULT.md and the totals table.
