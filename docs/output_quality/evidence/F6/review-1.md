# F6 review 1

**Verdict: CHANGES.** One blocker. Independent reviewer, no code changed.

Reviewed: the F6 diff at 402c2d2b, and again at 72b32502 (the worker merged `oq/train-1` 9ff9039a during this review; the F6 source delta did not change).
Probes, both exit 0 with 0 surviving processes: `F6-rv1` (402c2d2b, 23 saved runs through `generate`) and `F6-rv1b` (72b32502, 6 saved runs plus the real page, the real child process and a server on 8811). Logs in `C:/t/vis-runs/logs/oq/`, scripts in `C:/t/vis-runs/scratch/oq/F6-rv1/`. Database off.
**Not judged:** suite F6-s1. Its log is still empty, and the head has moved since it was queued.

## Blocker

**B1. A pathway in which no step has a source now gets a drawing and an SBML, with no warning.**

- `refusal.PWML_ONLY` treats the whole message "PWML required-field gate failed" as a PathWhiz format problem. That gate also carries a content check: `no_defensible_reaction_support` (`pipeline/stage_contracts.py:364-404`; PRODUCT_CONTRACT 2, "no unsupported retained reactions"). The message does not name the check.
- Of the 14 saved runs that failed this gate, 3 failed on this check alone: PMC13438895, PMC13405594, PMC13474940.
- PMC13474940, tested on the real page at 72b32502: headline "Drawing and files ready", "not affected", svg 200, sbml 200. It draws `alanine -> fumonisin B1` and `sphingoid bases -> ceramide`. Neither step has support, and the check itself still refuses the drawn payload. The drawing puts no mark on the two steps. Before F6 this run was refused.
- The strict-quarantine route has the same hole, because that stop comes before the support check, so the check never runs. PMC12071552 at 402c2d2b: refused as `no_surviving_process`; the output view then draws two unsupported steps. (That run's own job ended earlier as diagnostic_only, so its page would not show them today. A narrower view of a released job could.)
- The other two are not wrong today: PMC13438895 gets two paper-stated steps back in the output view, and PMC13405594 now exports PWML.

Fix: in `generate._kept`, after the quarantine, refuse when `reaction_support_issue(payload)` returns an issue. This covers both routes and every scope, and judges what is really drawn. Give a plain reason on the page, with a message prefix that `serve._GENUINE` knows. The page must then not say "Drawing and files ready". Tests: PMC13474940 and PMC12071552.

## Answers to the seven questions

1. **Same data, view and version: yes, where files are made.** One child process makes the SVG and the SBML from one `_kept` payload, per attempt folder and per scope. Job lookup is unchanged, so one user cannot reach another's files. At 72b32502 the project's checker found 0 errors between drawing and SBML on six saved payloads. Reload serves the kept files. Old jobs: see S2. Limits: name, PubMed and PDF input were tested by the worker with the network or the parser replaced by recorded text.
2. **Quarantine stop: the move is right, once B1 is fixed.** On the saved runs the strict stop came from proteins without a database id. `_kept` runs the same quarantine again without the id rule, and that still refuses scope, type overlap, an empty core and a graph that does not close. The Stage-3 check is also skipped after a strict stop; run on the six drawn payloads, it complained only about missing protein ids.
3. **Required-field gate: the other causes seen are format only** (species without taxonomy, no biological state, entity without a place, enzyme not written as a complex). Support is the one content check in it.
4. **Hold-out: not narrow.** See S3.
5. **Changed tests.** The panel test and the mocked quarantine test are fair. Moving the required-field case to "PWML-only" follows the ruling, but it removed the only web test that kept B1 out. The new tests use a bare gate message and a supported payload, so they cannot see B1.
6. **Page safety.** Templates escape, paths are scrubbed, no stack trace seen. Slow drawing: see S1.
7. **PWML bytes and golden-seam files: the F6 diff touches none of them** (it changes only `vision/refusal.py`, `vision/web_routes.py`, `web/`, tests and docs).

"cell" in the drawing against "cytosol (Type III taste cell)" in the SBML is not a mismatch. In the saved sour-taste files they are two places, and the drawing has "cytosol" too.

## Should-fix

- **S1. Waiting drawings can stall the whole site.** Every first visit to a result page now starts a drawing, and each waiting request holds a server thread for up to 30 s. With one drawing in progress and 45 panels waiting, `/help` took 29.0 s (0.03 s before; with 2 waiting, no delay). A second visitor waits 30 s and then reads "No file for this view ... busy" under the headline "Drawing and files ready". Answer busy at once and let the panel ask again by itself.
- **S2. `CACHE_VERSION` is still 5.** A view refused earlier under the old rule stays refused: with an old marker in place the page says "Drawing and files ready" and the panel "No file for this view" (svg and sbml 422). Set it to 6. The merged OQ-50 changes the drawing as well.
- **S3. The test hold-out excuses every molecule the SBML marks `hasSpecies="false"`,** not only Kir2.1 and 5-HT3A. On two other saved runs that is 5 and at least 10 names. Hold out exactly those two names, or remove the hold-out if OQ-50/OQ-78 closed the gap.
- **S4. The "every scope" end-to-end test cannot catch a scope mix-up.** In the saved files the four scopes of the fixture are byte-identical. Add a payload whose scopes differ; PMC11487621 does (paper against default).
- **S5. Some runs may be refused only for missing ids.** RESULT section 7 counts all 66 `strict_technical_gates_blocked_export` rows as content. In 10 of the strict ones the saved gate reports name only "missing a UniProt or DrugBank identifier", which the ruling counts as PWML-only. All are from August and September; whether today's pipeline still stops there was not checked. Check it and correct the table.
- **S6. Wording.**
  - The job list says "Drawing and files ready" for a job without kept data, while its result page says "Could not build".
  - "The PWML export refused this view" is no longer the true reason.
  - `help.html` says drawing and SBML "always match"; true only once the link-end gap (OQ-78) is closed.
  - The email says "did not complete" for a job that has a drawing and an SBML (`postrun.py`, by reading).
- **S7. "Open original" opens our SVG under a policy that blocks its inline styles** (`FILE_CSP`; the other SVG route uses `SVG_FILE_CSP`). By reading only. Older than F6, but this is now the main drawing: look at it in the browser test.

## Correction to my own probe

`F6-rv1` also printed drawing-against-SBML errors ("R2 (payload 1)" and others). I do not count them: the Stage-3 check had run on the same object just before, and the head was older. `F6-rv1b`, without that step and on the newer head, shows none. I did not separate the two causes.
