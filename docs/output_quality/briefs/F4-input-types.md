# F4 (Sonnet, high effort): every input type works through the web form (criterion A1)

(Open every dispatch with the two hype paragraphs of RULES.md, verbatim.)

Read `docs/output_quality/RULES.md`, `C:/t/vis-runs/status/PO-PLAN-2026-12-11.md` (A1) and the read-only map
`docs/output_quality/evidence/F4/input_map.md` (all line numbers there are for oq/integration @ 119e7c83; re-check them).
Worktree `C:/t/oq/F4`, branch `oq/F4-input-types`. Scratch `C:/t/vis-runs/scratch/oq/F4/`.

## Required (confirm each defect in the code first; report a different cause instead of fixing)

The five inputs: pathway name alone, pasted text, PubMed IDs, uploaded papers, a mix. A1 = each works through a real
browser submit. The map found:
1. /submit has ONE mode per submission; inputs of other kinds are silently dropped (app.py:290, 294-315). Make /submit
   accept any combination of name, pasted text, PMIDs and files in one row, passed to ONE PathwayRequest (texts, pmids,
   pdf_paths, scope all exist already; check driver_bridge.py:151-211 combines them: name finds papers only when no
   own papers are given, or is added to them: decide, document, and keep user's own inputs as tier 1).
2. Pasted text is not on /submit (only /search). Add a textarea (limit 200 000 chars, a visible error, never a silent cut;
   also fix the silent truncation at search_routes.py:203 if it is inside your boundary and trivial).
3. Text files (.txt) are refused (limits.py:249-256): accept .txt/.md plain text up to the PDF size limits.
4. Organism is required for a name (app.py:282-284). The product wants "name alone". Find what the pipeline does with
   no organism (scope, eligibility screen, search query). If it works, make organism optional on /submit; if it needs
   an organism, keep it but default to the organism the name search finds, and record the choice as an open question.
5. A bad PMID or PDF refuses the whole job (driver_bridge.py:201-203): keep that (never a dropped input) but make the
   message name the input; do not change the rule.
6. Any dropped input must give a visible message.
7. SBML is not produced for the web worker (map section 2, "SBML: not produced for the web"). Do NOT fix here; list it
   as a finding with the file lines and tell the coordinator in the first lines of your final message.

## Boundary
`src/t2pw/web/` (app.py, templates, limits.py, views.py, search_routes.py), `src/t2pw/service/inputs.py`,
`src/t2pw/service/driver_bridge.py` (input combination only), `tests/test_oq_F4_*.py`, results and evidence. Nothing
under pipeline/, mapping/, rag/, curation/, llm/prompts/, vision/. PWML output unchanged (A13).

## Check
Tests with the web test client (no network, no LLM): each of the five types, a mix of all, each refusal message,
the silent-drop cases now visible. Existing web tests (find them: grep tests for `web.app`) must pass; edits to them
only where the old assertion is the removed one-mode rule, listed in the RESULT. Queue rules per RULES section 3.
Later (Monday) the browser submit of each type runs on port 8811 from the worktree (map section 3); build the
worktree so that works, and write the exact start/stop commands in the RESULT. Commit code and tests first, then run tests.
