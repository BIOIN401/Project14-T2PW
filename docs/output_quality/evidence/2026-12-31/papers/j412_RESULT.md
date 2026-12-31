# Job 412 result: the paper checker built; step 3 run on the 30 standard rows; S1 waits for the reviewer
Branch slim/fetch-j412, commits 49f13264 (checker) and 5292c52c (choice moved into search.select). Not merged, not pushed. Weekly usage 80% at the start.

## Build
- New `inputs/check.py` (141 lines), `llm/prompts/paragraph.txt` (12), `search.py` +58/-14 (select(), by_ids(), europepmc size arg, three Candidate fields), `name_search.py` +3/-1, `received.py` +22/-1 (rows "paper check"). t2pw_slim total 237 added, 17 removed (prompt included). Test file `tests/unit/test_j412.py` 43 lines, 4 tests. Unit suite: 809 passed, 0 surviving processes.
- Flow: today's candidates, plus Europe PMC body search by step (job 410's exact query form, cached), plus records of the new PMIDs (EXT_ID batches of 100), plus up to MAX_JUDGED (30) of the unjudged judged. Passed papers ordered by steps hit in body, then abstract; 12 full texts fetched (pubmed.fetch); plain score; model reads at most 4 paragraphs of the top 6; pick: organism, checked, plain, today's order.
- search.json gets a "check" block; received.json rows "paper check" (each fetch, scores, steps accepted, fetches not made, extra judged).
- ERRORS.md row: not written, the brief gave no number.
- Reaction index (job 411): not built. BioREx TSV plus relation.tsv.gz fetch, a union-find over ChEBI groups, ids on steps, and the pair rules would pass the 60-line limit. Add later as a fourth candidate source.

## Cause for the shape of the check
Today 59 papers read of 2,028 found, 33 abstract only (job 410). The checker finds papers by step, reads them whole, and keeps the model to a few paragraphs.

## Step 3 (scripts: step3.py, sum3.py; output step3_table.txt, step3.jsonl, accepted.jsonl, data/, sample40.jsonl)
Per row table is in step3_table.txt: today's read papers (text source, plain, checked) against the checker's 3 (source, full text, plain, checked). Source tags: today, today-tail (in the saved candidates, not kept), body search; "+body" when the step search also returned it. Rows 401-502 were run before the tag was added, so their source shows "?".
- S2: rows with at least one full-text paper that states a database step: today 11 of 30, checker 16 of 30. Pass (bar met by 5).
- S3: most fetches in a row 12 (cap held, not_fetched 0 everywhere); cost of the check $0.0775 (under 0.40). Pass.
- Rows where the 3 differ from today's: 17 of 30. 4 rows (401, 408, 412, 510) have no paper passing relevance, today or new.
- S1 (reviewer reads sample40.jsonl, 92 accepted triples, 40 drawn with seed 412): not graded. My glance at 4 shows a fault: row 509 r12 (CBDA to CBD) accepted on a pharmacokinetics paragraph (looks wrong); row 506 r11 accepted on a one-line fragment that names l-serine and l-tryptophan only. Cause visible in check.touched: a step with several left molecules is touched when any one left name and any right name occur, as the brief defined. A stricter touch (every main molecule of one side, or each side one name) is a candidate fix if the reviewer finds under 32 of 40.

## Notes
- Scratch files went first to C:/t/slimfetch/j410 (common.J) and were moved to j412; j410 data untouched.
- The step 3 "old" scores use a fresh fetch of today's read papers, so a paper recorded abstract_only in the run can show full text now (525 PMID 38047680); S2 today counts only papers whose run text_source was not abstract_only.
- Steps come from the saved pathway.json (db evidence, not neighbour), not the pre-extraction frame, so a few Rhea-only steps are in the count.
- Step 4 not run.

## Review-fix commit (after the S1 verdict, 37 of 40)
Lines (t2pw_slim / tests): see numstat in the report; unit suite 810 passed, 0 surviving processes.
1. `check.choose` (pure): order is organism, checked, plain only for a checked paper, today's order; a rejected paper keeps its place.
2. `_ask` returns a reason on a failed call or unreadable reply; `rec["check_failed"]` and a received.json row "check failed, not 'checked 0'".
3. `select` builds a pool of passed papers plus unjudged body hits of a good organism; `choose` keeps an unjudged paper only if the model accepted a step; a paper relevance said no to is never in the pool.
4. Test `test_choose_rejected_paper_keeps_today_place_and_unjudged_needs_a_step` (literal input). The pool line in `select` is not unit tested (needs the network); replay only.
5. play2.py and row2.sh (not in the package), diffs against C:/t/r4/play.py and row.sh:
2c2
< "haiku-x" only the prompts that read paper text (extract, gap). The rest goes to Gemma. Gemma's replies are shared by all arms, so a same question gets the same answer."""
---
> "haiku-x" only the prompts that read paper text (extract, gap). The rest goes to Gemma. Each arm (run tag) has its own model-reply cache C:/t/r4/llm/<arm>; the database cache is shared."""
18,19c18,19
<         super().__init__(s, cache_dir=R / "llm" / "gemma")
<         self.other = LLM(dataclasses.replace(s, model=M[m]), cache_dir=R / "llm" / m)
---
>         super().__init__(s, cache_dir=R / "llm" / arm)
>         self.other = LLM(dataclasses.replace(s, model=M[m]), cache_dir=R / "llm" / arm / "other")
2c2
< # row.sh <tree> <arm> <row>. Skips a finished row. Stops at 90% weekly usage or when the round's logs pass $CAP (default 9.00, bench logs included, Angad's limit is 10).
---
> # row.sh <tree> <arm> <row>. Skips a finished row. Stops at 88% weekly usage or when the round's logs pass $CAP (default 9.60, bench logs included, Angad's limit is 10).
6,8c6,8
< u=$(bash C:/t/vis-runs/test-build/usage.sh < /dev/null 2>/dev/null | grep -oE '[0-9]+% used' | head -1 | grep -oE '[0-9]+'); [ -n "$u" ] && [ "$u" -ge 90 ] && { echo "STOPPED usage $u"; exit 255; }
< s=$(cat C:/t/r4/log/*.log | grep -h '^DONE' | grep -oE 'cost [0-9.]+' | awk '{s+=$2} END{print s+0}'); awk "BEGIN{exit !($s>${CAP:-9.00})}" && { echo "STOPPED spent $s"; exit 255; }
< PYTHONPATH=$WT/slim PYTHONUTF8=1 PYTHONDONTWRITEBYTECODE=1 $PY $M/docs/pwml_recovery_sprint/evidence/bounded_run.py --label "r4-$A-$n" --timeout 2400 --cwd $WT/slim --json $L.json -- $PY C:/t/r4/play.py $A $n > $L.log 2>&1 < /dev/null
---
> u=$(bash C:/t/vis-runs/test-build/usage.sh < /dev/null 2>/dev/null | grep -oE '[0-9]+% used' | head -1 | grep -oE '[0-9]+'); [ -n "$u" ] && [ "$u" -ge 88 ] && { echo "STOPPED usage $u"; exit 255; }
> s=$(cat C:/t/r4/log/*.log | grep -h '^DONE' | grep -oE 'cost [0-9.]+' | awk '{s+=$2} END{print s+0}'); awk "BEGIN{exit !($s>${CAP:-9.60})}" && { echo "STOPPED spent $s"; exit 255; }
> PYTHONPATH=$WT/slim PYTHONUTF8=1 PYTHONDONTWRITEBYTECODE=1 $PY $M/docs/pwml_recovery_sprint/evidence/bounded_run.py --label "r4-$A-$n" --timeout 2400 --cwd $WT/slim --json $L.json -- $PY C:/t/slimfetch/j412/play2.py $A $n > $L.log 2>&1 < /dev/null
