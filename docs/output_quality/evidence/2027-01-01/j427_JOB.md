# Job 427 (round 5, new arm): is the backed-share mark fair to additions? Saved runs only, no code change
Scratch C:/t/slimfetch/j427/. No worktree, no commit to any branch. Common rules: C:/t/slimfetch/ROUND5_COMMON.md.

Question: three changes in a row (jobs 423, 424's re-read of 423, 425) gained right steps, lost none, and still failed the backed-share mark. Does the share fall because of repeats and unclear steps they added, or because anything wrong came in?
Pairs (same model cache, differ only where the change bites): job 423 gemma@b1/k1 and b2/k2; job 425 gemma@b425a/f425a and b425b/f425b (see C:/t/slimfetch/j425/RESULT.md). Score rows: C:/t/slimfetch/j413/rows/<run>/ (old ruler) and C:/t/slimfetch/j424/rows/<run>/ (new ruler, job 424) where present; score any missing run with C:/t/slimfetch/j413/score.py (KEGG cache only).
For each pair, list every solid step in the fix run and not the base (and the reverse), with its scorer parts (a, b, c) and a label from its record: right, real but another pathway, a repeat of a step already there, wrong, unclear. Then give the share with each category taken out in turn: what each category does to the share.
Settles: if the share falls only through repeats, unclear or other-pathway steps, and no wrong step, say plainly that the mark punishes any addition whose evidence is thin, and that the mark needs fixing, not the code. If wrong steps explain it, say that.
Report also what a fair mark would look like, in one or two sentences, without changing STANDARD.md (Angad decides).
