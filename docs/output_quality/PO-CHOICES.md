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
