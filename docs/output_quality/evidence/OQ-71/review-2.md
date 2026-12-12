VERDICT: CHANGES
Reviewed: oq/OQ-71-regulator-annotation 95686a1e..450e8ac3 (code 0d040710)

The change closes review-1 should-fix 1 ("inhibitor", "activator", "activator of"). But it also gives a sign to passive words, and the SBML then states
the regulation the wrong way round. Review-1 finding 1 warned about exactly this ("Never add passive forms ('inhibited by') without swapping the ends").

Findings (most severe first):

1. [blocking] src/t2pw/clean_model/vocab.py:66-77: `icls` is a substring match, so "inhibited_by", "activated by", "induced by", "repressed by" and "stimulated by"
   now return inhibition/negative or activation/positive. Nothing swaps source and target. Before this commit they were `other_unsigned/unsigned`: no claim, word kept.
   - The word is real. `runs/2026-08-02_2130/papers/PMC12421875/strict/merged_payload.json`, interaction 1: "MenD" `inhibited_by` "1,4-dihydroxy-2-naphthoic acid (DHNA)",
     evidence "MenD can be allosterically inhibited by DHNA". `service/reaction_verifier.py:245` also names "inhibited_by" and "activated_by" as words it expects.
     Frequency: 1 row in 582 saved stage-1/merged payloads, 0 rows in 683 saved final payloads. That run has no final payload.
   - Same fact put in the menaquinone payload (its DHNA -| MenD link restated as "MenD inhibited_by DHNA"):
     before: `kind=other_unsigned sign=unsigned SBO:0000342`; now: `sourceName=MenD targetName=DHNA kind=inhibition sign=negative SBO:0000169`, so MenD inhibits DHNA.
   - It also creates wrong core SBML, not only annotation. In the showcase chlorophyll payload, "FLU complex inhibition GluTR1 complex" restated as "GluTR1 complex
     inhibited_by FLU complex" makes HEMA1 (GluTR1) an inhibitor modifier (SBO:0000020) on "Glu-tRNAGlu reduction to GSA", the reaction HEMA1 itself catalyses. The old vocab writes no such modifier.
   - The drawing already has this fault (`icls` draws the bar from MenD to DHNA). Copying it into the SBML makes the two agree on a false statement.
   Fix, small: in `_drawn_sign`, return None for a passive word (for example `re.search(r"\bby\b", normalise(raw))`), so it stays unsigned as before. Add a test for
   "inhibited_by" and "activated by", listed as a known drawing-side gap next to the seven words. The full fix reads the passive as active with the ends swapped, in the drawing and the SBML
   together; that is drawing-owner work. Check: `classify("inhibited_by") == ("other_unsigned", "unsigned")`, and the two cases above give the old output.

2. [should-fix] same lines: negated and reversing phrases now get a sign too: "does not inhibit" and "relieves inhibition of" become negative, "prevents activation of" and "blocks activation of"
   become positive. All were unsigned before. None occurs in the 90 distinct words of the saved payloads, so this is not blocking, but the same guard can cover them.
   The module docstring's "never a guessed sign" no longer holds for them.

3. [nit] vocab.py:76: the comment "the SBML never reads a different sign than it draws" is untrue for the seven words the test file pins (promotes, enhances, blocks, prevents, antagonizes,
   up-regulates, down-regulates). The module docstring (lines 4-6) still says the sign comes from `interaction_types`; it now comes from `icls` first.

4. [nit] vocab.py: every signed row of `_TABLE` is now unreachable for `classify`, because `icls` signs them all first. They are still useful as the test's word list.

5. [nit] builder.py:202: a word signed only by the substring match is reported with `match_type="table"`.

6. [nit, docs] RESULT section 7 says "there is ONE word list, the drawing's" and does not mention the passive forms. The STATUS line at the top still names only `e668fcdb` and review-1.

Checked and found sound:
- Boundary: one source file, one new test file, the RESULT doc. No existing test edited.
- Callers: `classify` and `is_mapped` are called only by `clean_model/builder.py:201-202`. The PWML exporter does not import `vocab`; `pwml/interaction_types.py` only names it in a comment.
  The other `classify` functions in src/ and tests/ are unrelated. `sbo.py` does already import `icls` the same lazy way.
- Import cycle: none. `vision/diagram` imports nothing from `clean_model`; `vision/generate.py` imports `clean_model` lazily. Calling `classify` first in a fresh process works
  (0.09 s, 93 modules, no streamlit). Pillow is in requirements.txt. A clean_model -> vision dependency already existed in `sbo.py` and `sbml.py`; it is now reached on every interaction. Acceptable.
- Relationship words: 1265 saved payload files (488 final_payload, 195 final_mapped, 291 merged, 291 stage1), which include oq-wA2, the d1203 showcase, ent-item6 and the `runs*` folders. 90 distinct words.
  New SBML sign equals the drawn sign for all 90. Exactly two words changed: `inhibitor` (right) and `inhibited_by` (finding 1).
- No sign lost: every word of `_TABLE` and `PWML_INTERACTION_TYPES` returns the same kind and sign from the old and the new vocab. That covers promotes, enhances, blocks, prevents, antagonizes,
  up-regulates, down-regulates, inhibits and represses.
- ent-item6, old against new SBML: one line differs, interaction i_4 (2,3-dihydroxybenzoic acid -> EntB, `inhibitor`), other_unsigned/unsigned/SBO:0000342 to inhibition/negative/SBO:0000169.
  Reaction modifiers are unchanged. libsbml: 0 errors on both, same warnings (80501 x5, 80601 x24).
- The new tests fail without the fix: the test file's cases called directly against the old vocab.py (scratch copy) give 97 pass, 10 fail; against the head 107 pass, 0 fail.
- Focused log OQ-71-f2: 722 passed, 1 skipped, BW_EXIT 0, 0 surviving processes, tree pinned to C:/t/oq/OQ-71.

Not checked:
- Suite on this head: `OQ-71-s2.log` exists but was empty (0 bytes) when I looked. SMOKE and the golden tests are not confirmed for 0d040710.
- pytest was not rerun; the test cases were called by a script.
- SBML of the other 12 saved pathways was not diffed old against new. No relationship word in their saved payloads changes class.
- The passive cases are real payloads with one true link restated by my script, because the one real `inhibited_by` row sits in a run whose SBML export is refused ("PWML required-field gate failed").
- The old-tree scratch copy lacked the id data files; that affects ids only, not interactions or modifiers.

Process note: one of my light scripts (test cases) ran while another light script of mine was still running. No heavy job and no lock were involved.

Scripts and outputs: C:/t/vis-runs/scratch/oq/OQ-71-review2/ (words2.py, passive2.py, passive3.py, oldtest.py, p2_old.txt, p2_new.txt)
