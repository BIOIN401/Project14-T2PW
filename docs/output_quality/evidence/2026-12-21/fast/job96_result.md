# Job 96: a paid run that survives model and database faults

Branch slim/fetch-j96. Code 6dd4e55e and c7412d19 (review), docs 51847435 and 1546cb3c, merge 0407d869. Not pushed or merged. No model call was made.

## Done
1. Cut reply body (IncompleteRead) is retried.
2. Text error code: retried as 502. OpenRouter documents the code as a number equal to the HTTP status (pages in web/).
   A 200 with an error means the generation failed, so it is asked again, at most 4 times. A missing code stays 400.
   HTTP 408 is retried. An error on choices[0] is no longer read and cached as a good answer. Fields of the wrong type
   are an empty reply. Half a surrogate pair no longer crashes the cache write.
3. Any failed model call (also an unreadable cut reply) puts "Steps may be missing, model calls failed: N. Last model
   error: ..." at the start of the message and in notes.md. Status is unchanged.
4. Stop message: database copies only when there are some; the last model error is appended (scrubbed).
5. Two timeouts in a row on one call end all model calls ("incomplete", the existing refusal path), so a hang costs 2
   tries, not 5 per call. A timeout, another error, a timeout does not trigger it.
6. Rhea: 900 s of waiting per run in all, then skipped; 60 s per try (it answered in about 39 s on the day, above the
   old 30 s). 520 to 524 are retried. Each Rhea stage notes once which steps or enzymes got no answer. Rhea host only.
7. PathBank database dropped after connect: "not reached: <error type>", later lookups run.
8. row.sh: row timeout 2700 -> 5400 s (C:/t/fast and the repo copy).

## Review
APPROVE WITH CONDITIONS (j96rev/VERDICT.md). All four fixed. Removed as named: the model-step test in report.py, the
Rhea failure counter, and the finish_reason "error" branch with no error object (such a reply is now read as it stands).
Differs from the reviewer's patch: his timeout rule also fired after a 429 then one timeout; here both must be timeouts.
Merged slim/loop aa9373c7 (docs only) first.

## Proof (final code)
- Unit tests: 471 passed, 0 survivors.
- hang.py: real run() on fresh24/212's request, empty model cache, a socket on 127.0.0.1 that never answers, 2 s limit
  (the message still names the 300 s setting): incomplete after 2 requests in 7 s, json and SBML written (hang.log).
- Replays dev24/121 and set32/s_pterin: solid lost 0, gained 0; outputs agree (compare-r2.log, check-r2.log).
  fresh24/212 was replayed on the first commit only.
- cut2.py, slow.py, nollm.py: run on the first commit; the client and timeout paths they test are unchanged.
- outage.py, 8 steps, closed port: 121 s, the same as base, and now one note naming the 8 steps. The first commit's
  30 s no longer holds: a fast-failing outage costs about 15 s per query until 900 s are spent.
- The 900 s rule itself: unit test with the spent time set on the object; the reviewer's blip run used his patch.

## Not tested
A real OpenRouter error or cut reply, a real MySQL drop, a full uncached run.

## Open
- A reply that trickles never times out; only the row wrapper stops it. Failed tries are not in the cost record.
- A run with no step writes no pathway.svg: drawing fails with "max() iterable argument is empty" (seen in hang.py).
  out/drawing.py was not to be touched (job 97).
- row.sh calls every incomplete run a refused key or credit; after a hang the reason is in summary.json.

## Lines
t2pw_slim/ +111 -40. tests/ +127 -0. run.py stays at 400. The review commit alone: t2pw_slim/ +41 -33, tests/ +40 -29.

## ERRORS row (added)
A77, see slim/ERRORS.md.
