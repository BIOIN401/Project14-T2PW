# Review of job 430 (measurement fix), branch slim/fetch-j430 at 3cde8d39 against slim/loop 2c4e17b7

APPROVE WITH CONDITIONS

## What I expected before reading the report
The diff moves `line` and `main` out of backed.py into a new backed_pass.py, adds a read-only cache (`Frozen`), a fetcher
that never sends (`Offline`), a fixed day so old "not found" entries never expire, an answer hash, and a pair report.
Where it could go wrong: a miss returned as None turning into a silent fail or cannot; a module-level fetcher in the judge
path that bypasses `rec.f`; an answer hash that depends on order; a pair match that pairs two different steps and hides a
loss; hold rows printed by name.

## My own numbers (all through bounded_run.py, 0 survivors each)
- Frozen pass on C:/t/slimfetch/j430/frozen, gemma@b2 and gemma@k2, `--pair b2 k2` (C:/t/slimfetch/j430rev/new.out):
  b2 BACKED 260/302 (86%), unjudgeable 42, solid 344; k2 255/297 (86%), unjudgeable 45, solid 342; missed 0.
  Both equal RESULT.md. Pass hash for these two batches: 871dc5b567c52f1a (773 answers). RESULT's ecd7606787d70f0b is
  over all 12 batches; loop1 and loop2 both print it (checked), s405_1 and s405_2 both print 91cb1a640e1f3d13.
- Judge unchanged: the 2c4e17b7 backed.py (git archive into C:/t/slimfetch/j430rev/old, driven by drive_old.py) through the
  same frozen pass gives byte-identical step detail files to the new tree for b2 and k2, and both equal the coder's
  det_loop1 files (cmp). The judge code itself is untouched in the diff; only `line` and `main` moved.
- Pair b lost backed steps: exactly six, all row 501, KEGG R07889 R07890 R07893 R07894 R07897 R07898, absent in k2.
  An independent name-and-verdict diff (check_pair.py, chk.out) finds the same six and nothing else lost from backed.
- Unit tests on 3cde8d39 (clean tree): 811 passed, FINAL SURVIVING COUNT 0.
- Failure path: an empty frozen cache, rows 401 and 501 (empty.out): both rows "NOT SCORED, missed N", listed apart,
  pass ends "missed 5  NOT A GOOD PASS". No live request, no crash.

## Step tables
Pair b (b2 to k2), loop scorer, from my run:
| row | step | base | fix | kind |
|---|---|---|---|---|
| 501 | trans-2-Enoyl-OPC8-CoA -> 3-Hydroxy-OPC8-CoA, KEGG R07889 | ppp | absent | lost backed |
| 501 | 3-Hydroxy-OPC8-CoA -> 3-Oxo-OPC8-CoA, KEGG R07890 | ppp | absent | lost backed |
| 501 | trans-2-Enoyl-OPC6-CoA -> 3-Hydroxy-OPC6-CoA, KEGG R07893 | ppp | absent | lost backed |
| 501 | 3-Hydroxy-OPC6-CoA -> 3-Oxo-OPC6-CoA, KEGG R07894 | ppp | absent | lost backed |
| 501 | trans-2-Enoyl-OPC4-CoA -> 3-Hydroxy-OPC4-CoA, KEGG R07897 | ppp | absent | lost backed |
| 501 | 3-Hydroxy-OPC4-CoA -> 3-Oxo-OPC4-CoA, KEGG R07898 | ppp | absent | lost backed |
| 501 | 12-oxo-dihydrophytoenoate -> OPC8-CoA, KEGG R07887, RHEA:54888 | none | ppp | added, backed |
| 518 | KEGG R11665, R11670, R11672 (three steps) | none | pcp | added, not backed |
| 501 | 3-Hydroxy-OPC4/6/8-CoA -> (empty output side), three steps | fpp | fpf | verdict change, unbacked both sides, not printed |
Backed 260 to 255 = -6 + 1. Solid 344 to 342 = -6 + 4.
This job changes no run, so it gains and loses no pipeline step. The scorer change itself (old judge vs new judge, frozen):
0 verdicts changed on b2 and k2. I did not re-label job 423's added steps from records (not this job's change).

## Findings
Condition 1 (note, not blocking; measurement integrity). backed_pass.py lines 41, 171, 219, 225: the per-row and per-batch
"answers" hash covers only the answers first read in that row, because Records.memo (backed_records.py line 26) and
Cache._mem keep earlier reads. Proof: gemma@b2 batch hash is b798bafa9fca73d9 in the coder's 12-batch pass and
720bef2092d0faff in my 2-batch pass; row 501 of b2 is 9414bbd9fbaa7d35 vs 29b0dff41f2c4a39; the verdicts are identical.
So the same answers give different row hashes, and two passes with a differing memoized record can give the same row
hash. The pass-end hash is sound (the union of every answer read). Smallest fix: print the hash only at pass end (drop
`answers` from row and ALL lines), or label them "first reads in this row". RESULT.md claims "per row and in all".

Condition 2 (note, latent rule break). backed_pass.py lines 222 and 233-234: `--pair` with `--hold` prints every lost and
added step by row, so hold rows would be named. Nobody has run it. Smallest fix: skip the step lines of pair_report when
`a.hold` (totals only).

Notes:
- Line 130: a base whose summary.json lacks llm.use.live_calls (None) prints "NOT A CACHE-REPLAY PAIR (base made live model
  calls)". Refusing is right; the reason is wrong. Print "live calls unknown".
- Lines 131-136: a row scored on one side only (unscored or missed on the other) lists all its steps as LOST or ADDED.
  Visible, over-reports, does not hide.
- Lines 164-170 and 215: a FetchError row is labelled "(missed answer)" even when the cached answer was a real empty one;
  such a row is listed apart while the pass can still say missed 0. Visible in "N not".
- A partial miss (for example a gene link) returns None to the judge and can turn into a fail or cannot on that row; it is
  counted on the row and flags NOT A GOOD PASS, so not silent, but the row still enters the ALL total.
- build_index writes kegg_entries.tsv into a frozen folder that lacks one (seen in my empty folder). Harmless to answers.
- backed_pass.py line 191 reads SLIM_CACHE_DIR: a line moved from backed.py, tests/set only. Pre-existing.
- marks.py still scores through a live fetcher (out of this brief).

Not proven: rule 3 of match_steps (a shared record) could pair a lost backed step with a different fix step citing the same
record and hide the loss; no such case in pair b.

## Rules
Files: backed.py 322, backed_pass.py 235, test_backed_pass.py 67 lines. No t2pw import, nothing in t2pw_slim. Tests use
real Cache and CachedFetcher in tmp_path and literal steps; no mocks, no monkeypatching. `Offline` is the live-off switch
where the fetcher is built, as the brief allows. Every share printed goes through backed_pass.line, which always prints the
unjudgeable count (also for 0/0).

## Lines
tests/set: +243 -63 (backed.py +8 -63, backed_pass.py +235). tests/unit: +67 -0. t2pw_slim: 0.
Could be deleted: the per-row and per-batch hashes (condition 1); the `noqa F401` imports in backed.py stay only for marks.py.

## What the report left out
- Row and batch hashes are order-dependent (condition 1); its "per row" hash claim does not hold.
- `--pair` with `--hold` names hold rows.
- The three unbacked 501 steps whose part c went pass to fail in k2 (fail c 30 to 33) are not in the pair report by design.

## Not checked
Job 423, 425 and 424 step labels from records (no KEGG reads done here); the 424-scorer numbers beyond the pass hashes
agreeing; prefetch mode live (no live requests allowed); rows of pb36, fresh24, dev24.

## For the product owner
Whether per-row hashes should be kept at all, or only the pass hash is the fingerprint the ruling means.

## Re-check of 8d130134 (the two conditions only), 2027-01-01

REQUEST CHANGES (one line left)

- Condition 1, hash: fixed. The row and ALL lines carry no hash now. Only the pass-end hash is left. It is the same for
  the same batch list whatever the order: k2 then b2 and b2 then k2 both give "773 answers read, hash 871dc5b567c52f1a,
  missed 0" (C:/t/slimfetch/j430rev/ord.out), equal to my 3cde8d39 pass. Why it holds: Records.load asks for every id
  a row wants, memoised or not (backed_records.py line 49), and Frozen.get records every hit, so the set of keys read is
  the union over rows whatever the order.
- Condition 2, hold: the pair report is fixed (pair_report `steps`, backed_pass.py line 132, called with `not a.hold` at
  line 235; new unit test). The scored-pass row lines go through `say` (lines 214, 217, 220), the apart list prints a count
  (228), and detail is skipped (229). One path is still open, and it was already in 3cde8d39 (I missed it in the first
  review): backed_pass.py line 198 prints `prefetch <row>: <error>` with no hold guard. So `--prefetch --hold` names a
  hold row when a fetch fails. It prints a row id and an error text, with no step or score. Smallest fix:
  `if r["err"] and not a.hold:` on line 197.
- Unit tests on 8d130134 (clean tree): 812 passed, FINAL SURVIVING COUNT 0.
- Lines of this fix: tests/set +7 -6, tests/unit +8 -0.

## Re-check of cd3e3b71 (the failed-prefetch line only), 2027-01-01

APPROVE

- Diff against 8d130134: backed_pass.py +4 -2. Line 200 now prints the failed-prefetch row only when not `--hold`. Line 201
  gives the count of failed rows, with no names.
- Every print path under `--hold`: 200 gated; 201, 206, 235 totals; 216, 219, 222 through `say` (off under hold); 228 batch
  path and totals; 230 a count; 237 pair totals only (`steps=False`); detail skipped. backed.py lines 318-320 cut the
  FetchError text before " for " under `--hold` (carried from slim/loop). No path names a hold row.
- Unit tests on cd3e3b71 (clean tree): 812 passed, FINAL SURVIVING COUNT 0.
- Both conditions from the first review are met. The notes in the first review still stand and do not block.
