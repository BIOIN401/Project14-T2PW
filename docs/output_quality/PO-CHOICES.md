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
| 15 | OQ-50: a step with no stated place, but whose enzyme has one | It may take the place of the enzyme, always shown as inferred, after an Opus biology check per step | orchestrator | show such steps as "location not stated" only |
| 16 | OQ-30: one step extracted twice under synonyms (5 of 8 runs) | Left to consolidation (OQ-41); extraction does not widen its name match, since a wrong merge loses a real step | orchestrator | widen the match in extraction |
| 17 | OQ-30: papers short enough for one chunk skip the duplicate fold | The fold runs there too, if an offline replay shows no wrong merge | orchestrator | keep short papers unfolded |
| 18 | OQ-30: two true steps that look exactly like the known wrong urea pair are lost in the fold | Accepted only if no saved run holds such a step; otherwise flagged | orchestrator | no fold for that shape |
| 19 | A7 names SBMLNetwork, which is not installed | Installed in its own scratch environment, never in the project's | orchestrator | check with libSBML only |
| 20 | OQ-30: the FPP step and the BioY source are lost in every run | Known losses; the source router may recover them | PO (accepted 2026-12-11) | another extraction round |
| 21 | Caption of a place the paper does not state | "location not stated" replaces "default place" | orchestrator | keep the old caption |
| 22 | A regulator acts on an enzyme that is only inferred on a step | The SBML does not write that regulator on that step, and records why; the drawing still shows the regulator acting on the enzyme | orchestrator | write it, labelled inferred |
| 23 | Place of the irinotecan liver oxidation and artemisinin steps 9 and 11 (choice 15 needs a biology check first; it could not be run) | They stay "location not stated" until a person checks them | orchestrator, open for the PO | a person confirms the enzyme's place, then it is shown as inferred |
| 24 | OQ-50: true places can make more lines cross | A rise is accepted only where a corrected place causes it; never a line through a label or box, or a covered badge. Accepted crossings: urea 11, lipid-a 21, irinotecan 13, irinotecan_live 12. One node per entity and place; a "same as" tag may overlap if it is readable and covers no name, count or badge | orchestrator | no rise at all, at the cost of wrong places |
| 25 | A compound's ChEBI id is proven wrong | The right id is taken from the row's own KEGG reference only if its record passes the same check and the formula agrees; an id that no longer exists is dropped; nothing is matched by name; otherwise the field stays empty and the item is flagged | orchestrator | leave every removed id empty |
| 26 | An enzyme has a place from a database, the step it works on has none | The enzyme stays beside its step; the place is shown as "from database" in the tooltip and in the SBML annotation | orchestrator | move the enzyme away from its step into that place |
| 27 | A complex contains a placeholder member named "Unknown" | The placeholder is removed, the complex stays and is flagged | orchestrator | keep a member that names nothing |
| 28 | What counts as the source of a place | A sentence of the paper that names the place and something drawn in it; else the database place of an enzyme there, labelled as such; else the items are shown as "location not stated". Words that are no place ("cell line") are never shown as one | orchestrator | show the place without a source, flagged |
| 29 | Organism in the web form | Optional: the pipeline works without one, and only checks that need a species are skipped | orchestrator | keep it required |
| 30 | Two rows describe the same step, one without an enzyme | They become one step only when both rest on the same sentence of the paper; otherwise both stay and are flagged | orchestrator | fold by name and molecules alone |
| 31 | The paper says "inactivated by X" | A reaction catalysed by X only if X is the agent and the object is a small molecule of the step; a protein as object means inhibition; if it is unclear, neither is drawn | orchestrator | read it always as inhibition |
| 32 | A quote names only the enzyme of a step | It is no source for the step: a step's quote must name one of its main molecules | orchestrator | accept the enzyme name alone |
| 33 | A step is two-way in the data but no quote says so | Drawing and SBML both show it two-way, and the legend says "both ways, not stated by the paper" | orchestrator | draw it one-way |
| 34 | Only the PathWhiz file of a run fails | The run still ends with drawing and SBML, with one line about the missing file. If the content itself is refused, there is no drawing, and the page says why | orchestrator | fail the whole run |
| 35 | A molecule is drawn only as the end of a regulation arrow | It is a species in the SBML too | orchestrator | leave it out of the SBML, or out of the drawing |
| 36 | Some quotes about a place are found in the paper and some are not | The place counts as stated when at least one found quote names it, and drawing and SBML give one and the same answer everywhere; otherwise it stays, marked as inferred | orchestrator | call it stated always, or drop the place |
| 37 | A pathway has no step with any support in the paper or the literature | No drawing and no SBML are offered, and the page says why | orchestrator | draw it anyway with a warning |
| 38 | Does every element need a quote from the paper? | No. Obvious, well-known elements stand as common sense, and a Rhea match counts as a backup source for a reaction. Only what has none of these is flagged, and nothing unquoted is presented as stated by the paper | product owner, 2026-12-12 | a quote for every element |
