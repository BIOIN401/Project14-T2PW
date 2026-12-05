# PO question: the biotin pathway has no drawing and no SBML because of two repeated compound rows

Checked by V34-4 (read-only), 2026-12-04. Run: `C:/t/vis-runs/new1203-out/legs/biotin/2026-12-04_1652/papers/PMC12642757/strict/`,
code `C:/t/vis34-sbml` at b434b767. Scripts and logs: `C:/t/vis-runs/scratch/sm-v34/v34-4/` (`rows.py`, `probe2.py`, `*.log`, `out/`).

## What failed

The biotin paper ran to the end, but nothing can be shown for it. Its final payload lists two compounds twice:
**7-keto-8-aminopelargonic acid (KAPA)** at rows 2 and 7, and **dethiobiotin** at rows 4 and 8. In both cases the
second row was added by the audit-repair step ("an accepted audit patch 'add' operation"). The PWML IR builder refuses any
two rows that share a name (`PWML_IR_DUPLICATE_NAMED_ROW`, `pwml/ir.py:870`, hard-coded on at `ir.py:1598`, rule C-050i).
It stops at the first pair it finds, so the earlier report only saw KAPA. The web server builds every format from that IR
step (`vision/generate.py:209-211`), so the drawing in all 4 styles, the SBML, the SBGN and the KGML all fail with the PWML
error. PWML is no longer a deliverable, but at the moment a PWML refusal still stops the deliverables.

## What the two pairs are (checked against the data)

| pair | identifiers | location | which reactions use it | verdict |
|---|---|---|---|---|
| KAPA, rows 2 and 7 | none on either (`db_status=unmatched`). Row 7 had KEGG C01092 (8-amino-7-oxononanoate, which **is** KAPA), but a name-plausibility check removed it | both "S. aureus intracellular" | BioF makes it, BioA uses it | same compound written twice |
| dethiobiotin, rows 4 and 8 | **identical**: PathBank 1932, KEGG C01909, ChEBI 42280, PubChem 445027, HMDB0003581 | both have the same two states | BioD makes it, BioB uses it | same compound written twice |

The two rows in each pair differ only in their evidence and source text and in one extra provenance step. Reactions point
at compounds **by name only** (for example `outputs: ["7-keto-8-aminopelargonic acid"]`), not by row, so no reaction is tied
to the second row. Showing each pair as one node therefore cannot connect a reaction to a different molecule, which is the
harm the C-050i check exists to stop (F-039, lipid IV A, where the two rows had different PathBank ids).

The SBML that can be built today without the gate (`_sbml(_kept(...))`) already shows each pair as **one** species, with both
reactions attached (KAPA: `s_2_cytoplasm`, used by BioF and BioA). That part is a faithful merge. However, it also lists
the second KAPA row and the second dethiobiotin row under `t2pw:unusedEntities` with the note "the paper names them but no
reaction or transport uses them". **That note is false**, because both compounds are used.

## Options

| | what changes | touches a biology path? | size | risk to other pathways | honest to the payload? |
|---|---|---|---|---|---|
| **A. Merge for display only, in vision, as a fallback (recommended)** | Only when the PWML step fails with exactly `PWML_IR_DUPLICATE_NAMED_ROW`, `vision/generate.py` makes a copy of the view where rows with the **exact same name, the same identifier fields (all empty or all equal) and the same states** become one row. It builds the IR from that copy for the drawing (svg/html/sbgn) and the kept graph for SBML/KGML. The `pwml` format still refuses. Each output records that the pairs were shown as one node | no (`src/t2pw/vision/` only) | S-M: about 40 lines plus tests | none for any pathway that exports today, because the new code only runs after that exact refusal. The golden-seam tests do not go through `vision/generate`. A pair with different names or different identifiers (the D-035 reference case PEtN-lipid A / modified Lipid A, or lipid IV A / IV_A) still fails | yes for the drawing: one node per compound, as the reactions say. Measured: biotin then draws (SVG built, offline), and the SBML loses the false "unused" notes |
| B. SBML only skips the PWML gate (the earlier report's smallest change) | `generate.py`: the `sbml` (and possibly `kgml`) branch skips `pwml()` | no | S: about 5 lines | none (same as A) | the SBML is served, but with the false "unused entity" notes. **No drawing**, so it does not meet "a PWML failure must not leave a pathway undrawn" |
| C. Draw both rows as two separate nodes | the second row gets its own key for display | yes if done in `pwml/ir.py` (the name key is there). Faking a renamed row in vision is possible but shows an invented name | M | low | **no**: two unconnected copies of the same compound, because no reaction points at the second row |
| D. Fix the cause before the freeze | (1) audit repair should not `add` a row whose exact name is already present, or (2) D-035 consolidation before the freeze. Dethiobiotin passes D-035 (identical ids). KAPA does **not** pass, because it has no ids, unless the C01092 removal is reviewed | **yes** (`pipeline/`, possibly `mapping/`), needs a D-xxx | M-L, needs the full no-regression proof | could change other pathways' payloads, so it needs the gold A/B | yes, and it is the real fix, but it is outside this track (merge gate 6) |

There is no lenient mode, environment variable or CLI switch that does any of this today.

## Recommendation

**A now**, as a VIS task for the rendering sub-orchestrator. It is the smallest change that gets biotin drawn and its SBML
served, it touches no biology path, and it cannot change any pathway that draws today. **D later**, as a separate biology
question. The audit repair adding a second row for a compound that is already present is the root cause, and it may also
affect other papers.

**Policy point you need to rule on.** D-035 (LOCKED) says that matching names alone are not identity. That rule governs the
canonical payload and the PWML exporter, and option A changes neither. Still, for KAPA the display merge rests on
"same name, no ids, same state". Please confirm that a display-only merge is acceptable on that basis when no reaction can
tell the two rows apart, or tell us to restrict A to pairs with identical non-empty ids. That restriction would draw
dethiobiotin as one node, but biotin would still fail on KAPA.

## Side note (biology, not for this track)

In the same payload, the BioB (biotin synthase) reaction outputs **glycogen** instead of biotin. This is an extraction or
audit error, and option A would draw it as written.
