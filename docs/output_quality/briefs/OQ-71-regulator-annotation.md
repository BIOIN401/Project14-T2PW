# OQ-71: the regulator of a transporter is in the SBML, and "allosteric activation" is an activation

Worktree `C:/t/oq/OQ-71`, branch `oq/OQ-71-regulator-annotation`, cut from `oq/train-1` `d38e3991` (integration + OQ-60 + OQ-70).
Rules: `docs/output_quality/RULES.md`. Two product-owner decisions, both small.

## 1. A regulator of a transporter goes into an SBML annotation

Rule: nothing the drawing shows may be missing from the SBML. OQ-70 (RESULT 11.2, 12.4) writes a regulator as a modifier on
reactions only and keeps a link onto a transporter in the model-level `t2pw:interaction`, with `annotationOnlyBecause`. A modifier on the
transport was refused because SBGN has no regulatory arc on a transport (`consistency.py`: `sbgn_regulatory_arc_missing`).
Decision: write it as an annotation in the same `t2pw:` style as `t2pw:transporter`, not as a modifier, so the cross-format check is
unaffected.

Steps: (a) find what the drawing shows for a link whose target is a transporter (`vision/drawing_model.py`, `vision/diagram/render.py`) and
what the SBML writes today; (b) confirm the gap on a hand-made payload and on the four study payloads before any change; (c) if part of it
is already written, name where, and add only the missing piece (regulator, sign, provenance, on the transport it regulates).

## 2. "allosteric activation" is an activation

`clean_model/vocab.py` reads it as `other_unsigned`; the drawing (`render.icls`, substring match on "activat") draws it as an activation,
so the SBML disagrees with the drawing (OQ-70 RESULT 12.8 question 11, ruled by the PO: option A). Check how the drawing classifies the
same words, add the other allosteric spellings both must share (allosteric activator of, allosteric activates). Never a sign for
regulates / modulates / affects.

## Boundary

`src/t2pw/clean_model/export/sbml.py`, `src/t2pw/clean_model/vocab.py`, `src/t2pw/vision/drawing_model.py` only if the drawing disagrees
with the vocabulary, `tests/test_oq_71_*.py`. Golden-seam files never. An existing test is edited only where it encodes the old rule, and
is listed in the RESULT doc.

## Checks

- Each item has a test that fails on the base (run on a `git archive` copy of `d38e3991` in the scratch folder) and passes on the head.
- Focused run OQ-71-f1 and suite OQ-71-s1 on the committed clean tree, through the queue, only while `OQ50-WANTS-LOCK` is absent.
- Real data: the four study payloads, before and after (links onto a transporter, libsbml, species and reaction counts).
