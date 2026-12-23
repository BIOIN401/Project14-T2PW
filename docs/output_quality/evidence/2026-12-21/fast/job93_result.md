# Job 93: the new loop end to end on cached data

## Verdict
On slim/loop 561b400f (jobs 92, 94, 95 merged while this job ran) all 14 rows end cleanly and pathway.json, SBML and
drawing hold the same steps. No code commit. Two run stoppers found here were already fixed by job 95. Two smaller ones
remain in llm/client.py (below). No model call was made. 442 unit tests pass, 0 survivors.

## Method
- replay.py: the real run() on the saved request. HTTP from the shared cache; a miss goes live (free databases, no email,
  no key, no file download; OpenAlex, HMDB, Unpaywall, CORE refused; PathBank DB host blanked). Loop replies are the
  recorded ones in order. Every other model call is read from the reply cache by key; a miss fails like a real failure.
- Recorded replies: j87/cap (fresh24, dev24) and capture.py on frz-ck72 (pb36, set32; agent.jsonl matched line for line).
- before = same replay on 7c5f89a6 (git archive in before/). merged = 561b400f. "after" = 53459393 (kept in out/after).
- check.py (outputs agree), compare.py (solid steps), nollm.py (real LLM class, no key), lost.py, cut.py, shot.sh.

Rerun one row: `bash C:/t/slimfetch/j93/rows.sh <label> <tree> <set>/<row>`
Then: `bash w.sh check <tree> C:/t/slimfetch/j93/check.py <label> <set_row>` and compare.py before <label> <set_row>.

## Rows (merged head). Solid lost/gained against 7c5f89a6
| row | pathway, species | end | outputs agree | lost (right to keep) | gained | seconds (drawing) |
|---|---|---|---|---|---|---|
| fresh24/207 | Phospholipid biosynthesis, human | abstract_only | yes | 1 (0) | 0 | 60 (50) |
| fresh24/212 | Branched-chain FA oxidation, human | ok | yes | 0 | 0 | 2 |
| fresh24/218 | Sialic acid / GlcNAc degradation, E. coli | ok | yes (no solid step) | 2 (1, 1 disputed) | 0 | 2 |
| fresh24/223 | Cardiolipin, yeast | abstract_only | yes | 1 (0) | 0 | 42 |
| dev24/105 | Plasmalogen, human | abstract_only | yes | 0 | 0 | 11 |
| dev24/106 | Nicotinate, human, large | ok | yes | 0 | 0 | 22 |
| dev24/114 | O-antigen blocks, E. coli | ok | yes | 0 | 0 | 3 |
| dev24/121 | Phenylalanine, yeast | abstract_only | yes | 0 | 0 | 6 |
| pb36/5 | Purine, human, 139 steps | ok | yes | 0 | 0 | 305 (301) |
| pb36/30 | Enterobactin, E. coli | abstract_only | yes | 1 (0) | 0 | 55 (30) |
| pb36/34 | Ergosterol, yeast | abstract_only | yes | 2 (2) | 0 | 14 |
| set32/s_carotenoid | Carotenoid, Arabidopsis | ok | yes | 0 | 0 | 105 (102) |
| set32/s_pterin | Pterin, Arabidopsis | abstract_only | yes | 5 (3) | 1 (wrong) | 15 |
| set32/s_shikimate | Shikimate, Arabidopsis | ok | yes | 3 (0) | 0 | 18 |
Total: lost 15 (6 right to keep, 8 rightly lost, 1 disputed), gained 1 (wrong).

Judged from BACKED verdicts (lost.py) and my reading. Every lost step passes record and species except 223 r12.
- Right to keep: 218 r3 (RHEA:25257; enzyme label on it is wrong), pterin r18 r19 r20, 34 r14 (RHEA:46560), 34 r10
  (R04427). 34 has no reference set, so c is "cannot" for r10 and r14; that call is mine.
- Rightly lost (neighbour or wrong): 207 r21, 223 r12, 30 r20, pterin r21 r22, shikimate r16 r22 r23.
- Disputed: 218 r2 (N-acetylglucosamine kinase; scorer says c fail).
- Gained: pterin r11 (r21 without glutamate, folate step).
- Cause of the right losses: the loop stops after 6 dry searches, so the recorded steps of the last replies never come
  (218 11 of 14 replies, 34 10 of 14, pterin 9 of 12, carotenoid 9 of 11). 34 r10 is then dashed by the scope rule
  because the chain to ergosterol is missing. Replies were recorded under older prompts and cap 20, so a live model will
  behave differently. Row 218 goes from 2 solid to 0.

## Loop
It acted on 13 rows (new steps by turn in check logs; shikimate proposed none new). Every step has `why`. Places, turns
(106: 3, 121: 3, 5: 6) and enzymes are set; mirrored: 0 on every row. Scope does nothing where no compound equals the
subject (105 "plasmalogen" vs "plasmalogens", 223, 5, carotenoid, pterin, 114, 212, 218).

## BACKED and COVERED (wt91 backed.py, information only)
before: BACKED 195/299 (65%), failed a 7, b 3, c 23, cannot 73; COVERED 131/223 (59%), dashed 141 (63%)
merged: BACKED 191/285 (67%), failed a 7, b 2, c 15, cannot 71; COVERED 134/223 (60%), dashed 144 (65%)
backed.py stops the whole run on one Rhea HTTP 522 (seen 4 times today). Rerun until it finishes.

## No model (no key), real run()
- Melatonin biosynthesis, human: 53459393 crashed at "papers" (LLMError, no steps, no pathway.json). 561b400f: ok,
  4 KEGG steps, all files, 130 s of which about 127 s is one Rhea query timing out.
- Vanillin biosynthesis, Vanilla planifolia: failed cleanly, clear message.
- CLI with no key: "failed: OPENROUTER_API_KEY is not set...", exit 1, at once.
- Old tree only: a missed Rhea tie pick skipped the whole Rhea stage (34). Fixed by job 95.

## Faults still in 561b400f
1. llm/client.py:192 (read at :67). A reply body cut off raises http.client.IncompleteRead, which _post does not catch.
   It is not an LLMError, so in extraction the whole run fails at "extract". Proven with cut.py (127.0.0.1 socket).
   Fix: add `http.client.HTTPException` to that except tuple.
2. llm/client.py:120. An error body with a text code ("server_error") raises ValueError in read_answer. Same effect.
   Proven with cut.py. Fix: `code = err.get("code")`; int it only when `str(code).isdigit()`.
3. run.py:292/389. A run whose every model call failed for a reason other than 401/402/403 ends "ok: finished"
   (Melatonin). Fix: when a note holds "LLM call failed", add "model calls failed, see notes.md" to the message.
4. run.py:250. "what is left is only database copies" is said when nothing is left, and the cause is only in notes.
5. out/drawing.py draw(): 301 s for 100 solid steps, 102 s for 51, 50 s for 29 (all styles). Not a crash. pathway.json
   and SBML are written first; do not kill a run that seems stuck after them.
6. lookup/rhea.py:317-323 with lookup/http.py: a Rhea outage costs 4 x 30 s per failed query and nothing gives up.
   A large pathway could take hours. Fix: stop asking after 2 FetchErrors in a row. Check Rhea answers before the run.
7. lookup/pathbank_db.py:70-75: queries after connect are not guarded. A dropped connection skips the rest of the lookup
   stage (KEGG id by family). Fix: try around the loop, return "not reached". Not observed.
8. checks/off_route.py:25 _goal: "plasmalogen" does not match the compound "plasmalogens", so scope is off for the row.
9. Ergosterol (yeast) SBML holds lumped and engineered paper steps as solid (oxidosqualene -> ergosterol among them).
   Same before. Extraction quality, not a crash.

## Not tested without the model
The agent-4 prompt's live replies (link field, go tool), new extraction, second look, gap and name prompts for a new
name, relevance on new papers, a real 401/402/403, the cost record with real usage, PathBank DB, OpenAlex, CORE,
Unpaywall, HMDB, PDF downloads, --fresh, RAG, verify, extend. Run `python -m t2pw_slim config` before the paid run to
check SLIM_AGENT_CALLS and SLIM_MODEL: the replay forced 40 calls and the saved model.

## Dead end
I fixed the two stoppers (inputs/search.py judge, lookup/rhea.py choose), then found job 95 had merged the same fixes.
Dropped mine and fast-forwarded to 561b400f.

## Lines added and removed
t2pw_slim/ +0 -0. tests/ +0 -0.

## ERRORS row (text, not added)
| A73 | The merged loop had not been run end to end. On 14 cached rows it ends cleanly and outputs agree. Open: a cut or text-coded model reply still crashes extraction (llm/client.py); a run with no working model can end "ok"; drawing takes 100 to 300 s above 50 solid steps; a Rhea outage has no give-up; the 6-dry-search stop loses real steps on recorded replies. | Job 93, no code. Replay in C:/t/slimfetch/j93. |
