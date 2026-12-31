# The T2PW standard, set by Angad 2026-12-31. It judges every job from here on

What T2PW claims: **a main-route reconstruction at the sources' granularity, not an exhaustive enumeration.** No record claims more.

Judged in this order. The marks on every job are precision, connectivity and the gap measure, each pass or fail; a job passes only if all three pass. Coverage is reported beside them, not marked.

1. **Precision first.** Every element output is correct and traceable to a database record or a paper. A change that adds steps and lowers precision fails, however many steps it adds (job 412's checker failed this way: A237).
   Measured as the share of solid steps that hold up (`slim/tests/set/backed.py`), with wrong steps listed. Mark: not below today's.
2. **Connectivity.** One continuous chain from precursor to product, with no large gaps. Mark: no new break in the main route, counted by pieces and title molecule made.
3. **No jumps (corrected by Angad the same day: coverage is not a floor).** Coverage may fall as long as precision and connectivity improve. What is not allowed is a jump: two compounds next to each other in our main chain with several reactions missing between them.
   Measured as step granularity **against the answer key, never against our own output**: for each adjacent pair of compounds in the main chain, count the reactions the key needs to get from one to the other. 1 is an elementary step, 2 is a lumped step and acceptable, **3 or more is a gap** and counts against the change.
   Reported as the largest gap in the main chain and the number of gaps over two. Mark: neither may rise.
   **Coverage** (KEGG answer steps found; today 159, 162 and 156 of 183 on three runs, about 87%) is reported beside the marks as a number. It is not a pass or fail mark.
4. **Granularity follows the source.** A lumped step counts as that step. Never split a reaction finer to raise a count, and do not add side or cofactor reactions the pathway does not need.

So a missing tiny reaction is not a failure. A wrong or unsupported step is. A real hole in the main route is.

Because two equal runs differ by up to 5 confirmed steps, each mark is read on at least two runs a side, and the number of runs is given with every figure.
