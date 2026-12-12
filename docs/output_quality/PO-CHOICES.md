# Choices made for the product owner (for the OQ-82 report)

The product owner asked on 2026-12-11 that open questions be answered from the vision and listed here, so any of them
can be overturned. One row per choice. "By" says who decided: PO (stated in the plan) or orchestrator (from the vision).

| # | Question | Choice | By | To overturn |
|---|---|---|---|---|
| 1 | OQ-42: close the glutamate gap with an inferred transport? | Only if a source backs it, else a flagged open gap | PO | say "always close" or "never close" |
| 2 | OQ-70: the regulator of a transporter has no place in SBML core | Written in an SBML annotation | PO | drop the annotation |
| 3 | OQ-14 question 2: a long form with more words than letters | Refused as a full name (option b, built as OQ-17) | PO (stated default) | revert merge `119e7c83` |
| 4 | OQ-19: a refused id record and a later rejection share the same fields | Accepted: the later one is kept (option a) | PO (stated default) | option b, several values per field |
| 5 | OQ-00b U4, S7, A9, T2 reference questions | Defaults: U4 no; S7 unverified; A9 kept and flagged; T2 none | orchestrator | answer any of the four |
| 6 | "Allosteric activation" read as unsigned in the SBML | An activation, the same as the drawing | orchestrator | keep unsigned |
| 7 | "Paper only" view still shows database-added rows | They are marked; to be hidden in that view if F2 shows they mislead | orchestrator | keep or hide |
| 8 | Turning the new stages on changes the payload PWML is written from, but A13 says PWML output must not change | The PWML export gets a copy without stage-added rows; measured first. If it can't be done safely, it goes back to the PO | orchestrator | accept changed PWML output while the exporter keeps working |
| 9 | Consolidation drops ARG2 as an enzyme of the arginase step | ARG2 stays, marked as an alternative enzyme | orchestrator | let consolidation drop it |
| 10 | OQ-42: what counts as a source for the glutamate transport | A database transport record for that molecule; the place of GDH2 is not stated in the paper, so a rule resting on it is not a source | orchestrator | allow a visible rule label |
| 11 | Old rule P-20: no UniProt id from a gene symbol alone | Allowed in the source router only, under the five conditions of the F3 brief | orchestrator | keep P-20; more proteins stay without an id |
| 12 | Old rule P-17: no KEGG lookups | Allowed, because the plan names KEGG; built last, behind Rhea and Reactome | orchestrator | keep P-17 |
| 13 | Reaction direction from PathBank | Not used; only Rhea, Reactome and papers, as in the plan | orchestrator | allow PathBank as a fallback |
| 14 | Equivalence fixtures were to be recorded once, for OQ-12, OQ-30 and OQ-50 together | Recorded per task: OQ-12 on its own, OQ-30 later, so neither waits for OQ-50 | orchestrator, after the PO's "reorder freely" | record once at the end |
