# The T2PW standard, set by Angad 2026-12-31. It judges every job from here on

What T2PW claims: **a main-route reconstruction at the sources' granularity, not an exhaustive enumeration.** No record claims more.

Judged in this order. The marks on every job are precision, connectivity and the gap measure, each pass or fail; a job passes only if all three pass. Coverage is reported beside them, not marked.

1. **Precision first.** Every element output is correct and traceable to a database record or a paper. A change that adds steps and lowers precision fails, however many steps it adds (job 412's checker failed this way: A237).
   **Mark (ruled by Angad 2027-01-01, replacing "share not below today's"; job 427's version).** Read on pairs (see "How every comparison is measured" below):
   - An added step fails only if its own record shows it wrong (a record of another reaction, direction or organism, or of another pathway). An added step the scorer cannot confirm is not wrong for that reason alone.
   - The backed count of the fix run may not fall below the base run's on the same pair, unless every backed step lost is named with a reason from its record.
   - The share is counted over judgeable steps only (`slim/tests/set/backed.py`: a step is judgeable when all three parts pass or at least one fails; a step with no fail and a "cannot" is unjudgeable). **The unjudgeable count is printed beside every share, always: both figures or neither.** Leaving unjudgeable steps out makes the number look better with nothing improved, so a share without its unjudgeable count is not a reading.
   Wrong steps are listed by name with their record.
2. **Connectivity.** One continuous chain from precursor to product, with no large gaps. Mark: no new break in the main route, counted by pieces and title molecule made.
3. **No jumps (corrected by Angad the same day: coverage is not a floor).** Coverage may fall as long as precision and connectivity improve. What is not allowed is a jump: two compounds next to each other in our main chain with several reactions missing between them.
   Measured as step granularity **against the answer key, never against our own output**: for each adjacent pair of compounds in the main chain, count the reactions the key needs to get from one to the other. 1 is an elementary step, 2 is a lumped step and acceptable, **3 or more is a gap** and counts against the change.
   Reported as the largest gap in the main chain and the number of gaps over two. Mark: neither may rise.
   **Coverage** (KEGG answer steps found; today 159, 162 and 156 of 183 on three runs, about 87%) is reported beside the marks as a number. It is not a pass or fail mark.
4. **Granularity follows the source.** A lumped step counts as that step. Never split a reaction finer to raise a count, and do not add side or cofactor reactions the pathway does not need.

So a missing tiny reaction is not a failure. A wrong or unsupported step is. A real hole in the main route is.

Because two equal runs differ by up to 5 confirmed steps, each mark is read on at least two runs a side, and the number of runs is given with every figure.

## How every comparison is measured (ruled by Angad 2027-01-01; the written rule, not a method to remember)
1. **Cache-replay pairs.** Two identical live runs drift by about 50 solid steps each way, so a change is never compared with an older or separate live run. Every comparison is a pair: the fix run, then a base run of the current integration code on a copy of that same fix run's finished model cache, so the base makes 0 live model calls and the two differ only where the change bites. At least two pairs a change, each pair reported on its own, never averaged across changes or sets. A pair whose base made live model calls is not a pair and is not read.
2. **A score must not depend on when it ran.** Before scoring, every KEGG answer a row needs is fetched (through the machine-wide limit), and the score is then taken with live requests off; or the score is taken from a frozen copy of the cache. Each score records which was done and the hash of the answers it read. Two numbers are compared only when they come from the same scoring pass (the same answers).
3. **Sets apart.** Each standard set is reported on its own, never averaged with another.
