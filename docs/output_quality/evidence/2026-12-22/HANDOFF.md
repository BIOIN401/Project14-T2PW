# Handoff: T2PW slim, end of 2026-12-22

Read `CLAUDE.md`, `slim/RULES.md`, this file, then `slim/ERRORS.md` rows A67 to A78 by row.
Older state and the PathBank period: `docs/output_quality/evidence/2026-12-21/HANDOFF.md`.

## Direction (product owner, 2026-12-22)
A step counts when a paper or a database backs it for the species and it belongs to the pathway. Matching PathBank is no
longer the target. The model keeps updating one working pathway file, with light checks on each addition: databases first
each turn, papers for larger gaps, loose chemistry, every fitting step of one result added and checked on its own.
Report two scores with every change: backed and covered.

## State
Branch `slim/loop`. Nothing new goes to `slim/build-kdfkfd` or `main`.

| Job | What it did | Row |
|---|---|---|
| 86 | `go` tool: enzymes UniProt lists for a GO process in the species, with their Rhea reactions | A67 |
| 87 | Steps are added inside the turn, `pathway.json` is written each turn, cap 40 calls, stop after 6 empty searches | A68 |
| 88, 92, 94 | Scope rule: each step says why it belongs; a neighbour's step is dashed; a go-list step must join the file | A69, A72, A74 |
| 91 | `slim/tests/set/backed.py`, the two scores | A76 |
| 93 | End-to-end check on cached data, 14 rows | A73 |
| 95 | Tokens and cost in `summary.json`; a refused key or credit ends the run as `incomplete` | A75 |
| 96 | A cut reply, a hanging model or a database outage no longer crashes a run or lets it call itself finished | A77 |
| 97 | Drawing up to 3 times faster, same files | A78 |

Dropped: job 90, YeastPathways (A71). Not built: job 89, species check with conservation (below).

## What is proved and what is not
Proved by replay: 14 cached rows end cleanly, and pathway.json, SBML and drawing agree on each.
Not proved: how good the new loop's answers are. All loop replies used were recorded under older prompts and none calls the
`go` tool. The cost record has never read a live reply.
Against the code before the loop, those rows lose 15 solid steps (by the coder's reading 6 should have stayed, 8 were rightly
lost, 1 is disputed) and gain 1 wrong one. Most of the 6 are lost because the loop stops after 6 empty searches.

## Baseline to compare with (saved live runs of the older code; ck72, dev24 ck69)
| set | BACKED | COVERED solid | with dashed |
|---|---|---|---|
| set32 | 362/506 (72%) | 215/289 | 239 |
| pb36 tune | 666/826 (81%) | 448/672 | 518 |
| fresh24 | 159/314 (51%) | 96/277 | 115 |
| dev24 | 260/369 (70%) | 110/300 | 127 |
| hold, totals only | 85/126 (67%) | 50/135 | 91 |

Trust a change of 2 points on set32 or pb36, 3 on fresh24 or dev24, 1 on all four, and always read the counts.

## Next: the first paid run
Only after the OpenRouter top-up. Read the balance before and after: failed tries can be billed and are not in the cost record.

| Row | Pathway | Backed | Covered | Why |
|---|---|---|---|---|
| 204 | Pterine Biosynthesis, Homo sapiens | 11 of 18 | 6 of 15 | tests the scope rule and filling gaps |
| 120 | Lipopolysaccharide Biosynthesis III, Escherichia coli | 10 of 10 | 5 of 30 | tests building up from almost nothing |

    bash C:/t/fast/dev/run.sh C:/t/fast/bal.py                      # balance, before and after
    bash C:/t/fast/par2.sh C:/t/slimfetch/j92/live.txt C:/t/fast/loop1 C:/t/frz-loop1 2
    # then: tests/set/backed.py on C:/t/fast/loop1, and C:/t/slimfetch/j92/count.py on each run folder

`C:/t/frz-loop1` is the frozen worktree of the final code (4b12485a, 474 unit tests, 14 of 14 rows). Rhea took about 39 s per answer on 2026-12-22, so a first run
of a name can take 20 to 30 minutes in Rhea alone.
Read each step added by the `go` tool by hand: does it belong, and was a real step dashed?

## Open
For the product owner:
1. Job 89, the narrower version: a step also passes the species check when KEGG lists an ortholog of its enzyme in our species.
   It leaves out the protein family comparison, the same check for quoted steps, and the A45 re-read. Waiting; the product
   owner starts it fresh in another session. Do not re-run the old brief. wt84 holds its unfinished work: leave it.
2. A name that matches more than 8 ChEBI molecules gets no id. Accept as a rule or not.
3. Where the 14 hand-played runs are saved.
4. Delete `SLIM_EXTEND` and `SLIM_VERIFY` (both off).
5. `UNPAYWALL_EMAIL` is not set, so that source of open papers is not asked. Setting it is the product owner's choice.

For the next session:
- The scope rule does not run when no compound carries the pathway's name (42 of 106 saved rows), for example a plural name.
- Ergosterol keeps lumped paper steps as solid. A place from UniProt is still labelled "from the pathway".
- A model reply that trickles in never times out. `row.sh` calls every incomplete run a refused key: read `summary.json`.
- A run with no steps writes no drawing.
