# Labelling loose ends of finished pathways

A loose end is a main molecule that a solid step of the pathway makes and no solid step uses, or uses and none makes. For each line of your sheet decide what kind of end it is. `file` is the finished pathway (steps with status and scope, molecules with ids); `cid` is the molecule's id in it; `side` says what is missing.

One label each, from a record you opened (Rhea, UniProt, Reactome, ChEBI) or from the finished file itself, never from memory alone:
- gap: a step of THIS pathway, in THIS organism, that makes or uses it is missing from the solid steps.
- exit: it leaves for, or comes from, another pathway, or is a start, an end product, a carrier, a by-product or a protein. Nothing is missing.
- same: the step is there, under another name of the molecule or drawn backwards. Give both ids.
- bad: no real molecule, or a badly read name.
- unclear
Look at what the organism really has: a step whose enzyme the organism lacks is no gap.

Fill in, and add one column `next` at the end:
- label, sub (nowhere / dashed / start / end / byproduct / carrier / other pathway / name / backwards)
- record: the accession or id you leaned on (RHEA:..., UniProt accession, R-HSA-..., CHEBI:...), or "file rNN" when only the file decided it. An id you opened, not one you remember.
- why: one short sentence in your own words, no quoted text
- sure: yes / doubtful
- next: the molecule on the other side of the missing or leaving step, by name; "none" for an end product or a carrier

Judge every line on its own. Do not guess at how the list was drawn, and do not aim at a share of gaps.
Do not open: any other folder or file under C:/t/slimfetch than your sheet, this file, COMMON_LOOP.md and the pathway files your sheet names; not the other reader's sheet; not the evidence folder or NOW.md. Tell no one your labels before the end.
Limits: C:/t/slimfetch/COMMON_LOOP.md. No KEGG request, no model call. Rhea, UniProt, Reactome, ChEBI: two a second at most, 600 in all, stop on a refusal. Every script through bounded_run.py, one Python process at a time, in the foreground. If a safety filter stops you, save what you have, record it and stop.
Work in batches of about 30 and save the sheet after each. Every line gets a label.
