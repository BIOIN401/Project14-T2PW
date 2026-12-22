# Job 64 review (`1134335a..9030ac8c`): APPROVE WITH CONDITIONS

The fix is correct, general and drops no source. One number in ERRORS A46 is wrong, and the code can be about a third of the size.

**Conditions (before merge)**
1. MEDIUM, `slim/ERRORS.md:213` (A46): "loses 6 repeated solid steps, extras 17 to 12" is wrong. It is **8 steps, 17 to 10**, found 16 of 43 both.
   `p15.py` compared all molecules, so it missed r27 and r32 (NADP+ forms of r9 and r13). I ran the two cached replies through the real
   `_take`, `ground` and `_apply`: the old code gives the saved run exactly (28 solid, 17 extras), the new code gives 20 solid, 10 extras.
2. LOW, `llm/schema.py:32-50`: do it inside the old `_s`, with no `_text` and no `_CLOSERS`, and keep the four plain-string edits:
   `if "}" in s and "{" not in s:` / `s = s.rstrip("}], ")` / `s += "]" * (s.count("[") - s.count("]"))`.
   That is **+8/-5 instead of +22/-8**. Tested in a scratch copy: same result on every saved name, same p_15 replay, 351 of 352 tests.
   The one failure is the invented `HMGCR)` in the job's own test; drop it. All real cases hold a `}`; the `)` and lone-comma branches never fire.

**The four questions**
1. `[acp}` to `[acp]`: general and worth it. Without it the plant row 1 name would be `Hexadecanoyl-[acp`, still a second compound.
2. Names: 8373 replies and 811 runs, 9864 and 7582 distinct names. Only the 7 broken strings change; the other 485 names that end in a
   closer do not. Charges, locants, `NAD(P)`, `Fe(II)`, `[2Fe-2S]`, `4-hydroxyphenyl)ethanol` are unchanged. `_s` has no caller outside
   `schema.py`. Quotes are read as before, and 0 of 2994 saved quotes would change under either version. A name that is only `}` or `,`
   is now left out; none is saved.
3. True duplicates: yes, all 8. Each cites the same KEGG reaction as its clean twin (R02216, R01836, R01837, R01838, R02207, R02208,
   R02209, R01835), and every one of those ids, enzymes and enzyme ECs stays. r27 and r32 already joined r9 and r13 in the loop's first
   pass (merge rule 4, not this job). Lost: the step-level EC on r6 and r10 (still on their enzymes) and r27's later RHEA:14981.
   `RESULT.md` says the Merger adds the copy's evidence. It does not: `_take` logs a repeat and stops. Harmless here, the ids are equal.
   Plant 1 r2 repeats r1 (R01706, both solid); pb36 13 r51 is a possible copy of solid r19. No new solid step, so none to label.
4. Docs, all true except A46's replay numbers:
   README: KEGG REST, Reactome-only extend, AraCyc dump, tissue and cell-type states (126 and 82 saved steps use one), `checks_live`.
   BASELINE: final55 re-summed 205/289, 240, 28 of 32, same four failing rows; first run 35/139, 5 of 12, date and model confirmed.
   ERRORS: A30 is merged (`ece762e8` is an ancestor); gap search and search loop do read other papers on a PMID run.
   Nit, not in the brief: `ERRORS.md` "Order I would fix them in" still starts with B1, which is built.

**Measured** p_15: found 16 to 16 of 43, extras 17 to 10, wrong steps added 0. No live rows. No hold row is affected.
**Lines** `t2pw_slim/` +22/-8, `tests/unit` +10/-0, docs +27/-15 (BASELINE.md included). No name or id added to code. Files in the brief only.
**Tests** 352 passed, 0 surviving processes. No file over 400 lines, no `t2pw` import, no mocks, no environment read.
**Limits** The p_15 replay stops at the loop: later lookups were not rerun, so a live row can differ slightly.
**Product owner** Nothing to decide.
