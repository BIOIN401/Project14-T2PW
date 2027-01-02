# Job 434: is our search the short fall? Rank the right papers under today's queries and four changes. Count first, no model call

You can do this well: you will run our own search code by hand and see exactly where the right paper lands.

Scratch `C:/t/slimfetch/j434/`. No worktree, no branch, no commit, no slim edit. Code read from the main checkout
`C:/Users/Angad/Desktop/SummerBIOIN/Project14-T2PW/slim` (slim/loop 4637a01a). No model call, no OpenRouter, no KEGG. Live PubMed (E-utilities)
and Europe PMC requests are allowed, one at a time, through slim's own fetcher (`t2pw_slim/lookup/net.py`) and settings
(`config.load(Path(".../slim/.env"))`, passed by path: never open or print that file), at most 600 requests in all. Stop on a refusal and say so.

## Question (Angad 2027-01-02: "our retrieval just isn't pulling the best stuff ... try it yourself")
Facts already read in the code: `inputs/search.py` `pubmed()` sends esearch with no sort (PubMed's default order is newest first), so the 25
kept are the newest matches, not the best. `llm/agent_tools.py` `pubmed_search()` sorts candidates by full text, then number of sources, then
cuts to 8: the source's own rank only breaks ties. Name queries need the pathway phrase in title or abstract and the organism as a required
term (`ncbi_term`, `epmc_query`). `llm/gap_papers.py` gap queries need the molecule names in title or abstract. Job 237
(`docs/output_quality/evidence/2026-12-23/next/RESULT237.md`, data `C:/t/slimfetch/j237/`: right.json, good.json, rows.json) found 19 of 28
right papers matched no saved query, and the organism clause failed in 11 of those. Job 410 (`C:/t/slimfetch/j410/`) found body-text search
gives hits for 354 of 570 steps.

## Two sets
1. Name search: job 237's 28 rows with a right paper (their right papers as job 237 lists them).
2. Gap search: the breaks left under rule B whose cause is a dashed step or no step found, in b1, b2, w1, w2 (job 433 part 2 outputs under
   `C:/t/slimfetch/j433/out/B2/`; causes as job 432 / 433 count them, scripts in `C:/t/slimfetch/j433/`). For each break, the two molecules on
   either side. A "right paper" here: one whose text names both molecules and an enzyme or step joining them, for this organism or labelled
   as another species. Say how you judged it (script rule or your reading; your reading is AI-made, say so).

## Measure, per row: rank of the best right paper (or "not returned") under
- today: the exact query today's code builds, with today's order and cut (25 per source; 8 in the loop; 5 judged per gap search);
- (a) sort=relevance on esearch (Europe PMC: its relevance order, as today or with `sort` if today sends one: say which);
- (b) the loop keeps the source's rank, full text only breaking ties;
- (c) gap queries with the step's two molecules searched in the body text (Europe PMC full text), not only title and abstract;
- (d) the organism used for ranking (boost) instead of as a required term. Papers of another species stay labelled so.
Each change alone, then the best two together. Count per set: right paper inside what today's code would judge (the cut), before and after.
Also count wrong-looking papers that enter the cut (a short look at titles; AI-made).

## Pass mark for building (fixed now)
A change is worth building if, alone, it brings a right paper inside the judged cut for at least 5 more rows of set 1, or at least 10 more
breaks of set 2, than today, and pushes out of the cut no right paper today has inside it. Name each change that passes, and the fewest
lines it would take (where in the code, no code written yet).

## RESULT.md (write as you go)
Answer first: is search the short fall, and which change moves right papers up by how much. Then per-set tables (rows, ranks today and per
change), wrong papers let in, requests made, what was not done.

## Limits
Scripts as files (Write tool), run through `docs/pwml_recovery_sprint/evidence/bounded_run.py` (main checkout) with `--cwd C:/t/slimfetch/j434`,
PYTHONPATH on the main checkout's slim, a timeout, zero survivors. No `python -`, no heredoc into python, no `&`. Kill only your own PIDs. No
names or ids of pathways or compounds in any rule. Plain short sentences, no em dashes, no quoted paper text in RESULT.md.
