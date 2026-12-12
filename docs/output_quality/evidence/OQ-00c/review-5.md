VERDICT: APPROVE
Reviewed: oq/OQ-00c-kit-followups ed4dad04..0ceecdb8 (code 97ce3125: output_checks.py +73/-18, tests +143; 0ceecdb8 docs), with the whole source diff 15316a65..97ce3125 read.
Reviewer: fresh independent Opus reviewer, review 5. Probes and outputs: C:/t/vis-runs/scratch/oq/review5-OQ-00c/ (rv5_*.py, rv5-*.txt), all through bounded_run, 0 survivors each.

In one paragraph: review 4's blocking item is closed. I re-ran its enumeration on the new head and no wrong addition is silent on a step that names one enzyme. The row 5 fix accepts only the true OQ-20
rewrite: I removed, renamed, moved or re-roled every rewritten protein on the four real oq-wA2 payloads and every one was reported, including 132 cases that the round-4 code missed. I could build three
synthetic losses that the new acceptance hides. None of them occurs in any of 398 saved payloads, so none blocks. They are listed below with one-line fixes.

Findings (most severe first). No blocking finding.

  [should-fix] src/t2pw/vision/checks/output_checks.py:271: the "placeholder is never kept" exception reads `_is_sentinel(row)`, which is true for the name "Unknown" OR for PathBank id 9659 under any name.
    Failure scenario: a protein row {"name": "BioZ", "mapped_ids": {"pathbank_protein_id": 9659}} that no step uses. Integration's `_single_proteins` (generate.py:234) drops it, and head reports nothing;
    the round-4 code reported "protein 'BioZ' ... dropped before drawing". If a step does use it, step 2 still reports it (error: "enzyme 'BioZ' not drawn"), so only the unused row is silent.
    Not seen in real data: 0 named rows with that id in 398 saved payloads (291 placeholder rows, all named "Unknown"), and map_ids writes the id only together with the name "Unknown".
    Fix: accept only when `_k(row.get("name")) == "unknown"`. Beside this task: OQ-20 itself would drop such a named protein from both deliverables.

  [should-fix, already there before this branch] output_checks.py:279: the new same-field pass reads only wrappers (`was & set(ren)`). An ORDINARY enzyme, modifier or transporter that disappears from a step between
    the payload and kept is still reported nowhere (if another step uses it) or only as a "no step uses it" warning. Reproduced: 60 of 60 such removals on the real payloads are silent (irinotecan 26, urea 34),
    and 60 of 60 moves to another field; the same on ed4dad04, whose step 1 code is integration's. It does not happen today: 5469 actor fields on 39 distinct saved payloads, 0 actors lost and 0 added.
    Fix, as a follow-up: compare every actor, the wrapper read through `ren`.

  [should-fix] output_checks.py:1574: the one-enzyme rule compares NAMES, not enzymes. If two reference steps spell the same enzyme differently ("CYP3A4" and "cytochrome P450 3A4 (CYP3A4)") and the payload row
    carries both names, the long name counts as a second enzyme and the sibling excuses again. Reproduced: s1 a->b, s2 b->c, a cofactor of s2's record added to s1's step: head silent, integration reports (s1, cof).
    The same when s1 names no enzyme and s2 names the payload's one. `proteins[].aka` closes the first case when the reference lists it. No reference has either today (no two enzyme names of one reference share a key;
    the only steps naming no enzyme are artemisinin T11 and urea A10). Document it beside the residual of RESULT section 15. The set difference itself is right for a complex row that holds both ASS1 and ASL.

  [nit] output_checks.py:281: the message prints the folded key, not the name: "the complex 'bioacomplex' became the protein 'BioA'".
  [nit] output_checks.py:259-282: a wrapper that is a member of another complex and is lost from that complex is silent (before, the always-present wrapper error covered it by accident). Also, two steps with the same
    name and participants are paired by order, so a reordered kept gives a false error. Neither occurs in the 39 payloads.
  [nit] RESULT 15.2 says the six row5 tests "all fail on ed4dad04". True, but five of them call `_unwrapped_findings`, which does not exist there, so they would fail whatever the old behaviour was. Only
    `test_row5_model_vs_drawing_reports_no_step1_error_for_the_rewrite` shows the old defect. My mutation run below is the behavioural proof for the others.
  [nit] output_checks.py:1577: `ev =pm` lost a space.
  [beside the task, integration] OQ-20's rename does not cover `cargo_complex` (vision/payload.py:140 renames cargo, entity_1, entity_2 only): a transport whose `cargo_complex` is a wrapper keeps the old name and is
    drawn as a new compound. Head reports it ("transport 't' ... dropped before drawing"), which is the right alarm. 0 of 398 saved payloads have the field.

Checked and found sound:
  - Review 4 blocking item: rv4_enum2.py adapted to 97ce3125, all four pathways of oq00c-f, plus artemisinin, irinotecan and biotin of oq-wA2. One enzyme named: 0 silent. 11 silent in total: urea #12 (8) and
    artemisinin #6 (2), which name a second enzyme, and artemisinin #8 (1), which names none. Exactly the RESULT's residual list. A stricter run, where the finding must NAME the added molecule, gives the same 11.
    The one-enzyme counts match the RESULT table, up to how the two scripts merge duplicate names (196, 92, 334 against 330, 1420 against 1444).
  - As-run score: head equals ed4dad04 on oq00c-f (four pathways) and on oq-wA2 (the three I ran).
  - Row 5, real oq-wA2 payloads with integration's own `_kept`: step 1 findings 25 -> 0 (biotin 6, irinotecan 0, urea 10, artemisinin 9). I read all 22 accepted wrappers: 16 hold one protein of their own name;
    6 hold the placeholder and have functional name = protein name. No step names "Unknown" directly.
  - Row 5 mutations on the same payloads: protein row dropped or renamed (22 + 22), rewritten actor removed or moved to another field (68 + 68), reaction, transport or interaction dropped, participant removed,
    real complex dropped: all reported by step 1. Nothing that ed4dad04 caught is missed.
  - Row 5 synthetic: protein moved to another step, one copy of a duplicate step lost, one copy losing its enzyme, a wrapper as reactant or regulator lost, "Unknown" as a reactant lost, a two-protein complex gone,
    another protein in its place: all reported. Two wrappers of one protein on one step, and a wrapper over the placeholder with a functional name: accepted, correctly.
  - 39 distinct saved final payloads: old step 1 rows 265, head 4. The 4 are one real loss (protein ARG2 and its wrapper gone, oq41-kit-on and oq41-kit2-on). 17 interactions that were false losses (an end that is a wrapper) are gone too.
  - Kit pair from disk: oq00c-g-old to -new, model_vs_drawing errors 6/0/13/9 to 0/0/3/0, only the 25 row-5 findings differ, none new, scores equal. oq00c-g equals oq00c-f (checks, payload, SBML, drawing). tree-new holds exactly
    the committed output_checks.py (same sha256).
  - f8 log: HEAD 97ce3125, empty status; new 144 passed; old code 46 failed, 9 passed; round-4 code 11 failed, 44 passed (the 11 new tests); vision 456 passed, 1 skipped; ruff clean; every surviving count 0; BW_EXIT=0. The committed copy is identical.
  - Tests called directly on integration src + this output_checks.py: 00c 54 of 55, fixture-free 00a 70 of 70. The one failure is the coefficient-stub test, because that scratch tree lacks this branch's layout_metrics.py line; it passes in f8.
  - Nits of review 4: the parenthesised qualifier and the docstring are fixed and tested. Section 14 is corrected in place and says so.
  - No test weakened: the round only adds tests. Since the merge base the only changed assertion is the `provisional` label the brief asks for.
  - Boundary: output_checks.py, the layout_metrics.py one-liner, the two test files, docs. No cache, .env, settings or *quarantine_report.json; no golden-seam file. No pathway or molecule name in the new source code outside docstrings.
  - Merge preview with integration a19c3fc3: clean, tree 1e35dad5. Integration has not touched src/t2pw/vision/checks or the 00a tests since the merge base.

Not checked: SMOKE and golden-seam on the merge result (gate 4, for the merge); pytest and the vision chunk on the merged tree; the 19 fixture-using 00a tests on integration src; transport additions and wrong enzyme additions;
  a live run; the enumeration on urea of oq-wA2; a replaced protein that keeps the same name (no check compares the identifiers of payload and kept).

Rule slips: the implementer's evidence scripts use `rm -rf` on scratch folders (round5/OQ-00c-f8.sh:33 and :43, mktrees.sh:8), which RULES section 3 forbids and section 15 does not list. Mine: several commands per Bash call in places;
  my first irinotecan + biotin enumeration ended with exit 1 and no output after 40 s (cause not found, 0 survivors), and the reruns completed. OQ50-WANTS-LOCK was absent at every check; nothing was queued. Nothing in the worktree changed except this file.
