# Live test of job 295: dropped

Question: does it help when the search is shown which first steps have no database record yet, and may back them?
Ten plant pathways, twice without the change (a) and twice with it (b). Marks were fixed and the comparison script written before any result was read.

| Pathway | Confirmed steps without | with |
|---|---|---|
| h_203 | 8, 4 | 7, 6 |
| h_205 | 7, 6 | 7, 8 |
| h_206 | 11, 7 | 9, 9 |
| h_207 | 6, 6 | 6, 5 |
| h_213 | 6, 11 | 6, 7 |
| h_218 | 8, 7 | 7, 8 |
| h_219 | 0, 0 | 1, 0 |
| h_221 | 4, 4 | 5, 4 |
| h_222 | 4, 4 | 5, not run |
| h_224 | 4, not run | 6, not run |

| Mark | Needed | Result |
|---|---|---|
| T1 right gained minus right lost | at least 5 | **NOT met.** 1 gained in both runs, 0 lost in both. The 3 missing runs could lift the gain to 4 at the very most (`ceil.py`) |
| T2 wrong gained | at most 1 | at most 1, not labelled. See below |
| T3 rows with fewer steps in both runs | at most 2 | 0 in the 8 whole rows |
| T4 search calls | not above the cap of 40 | met, 15 at most |

T1 cannot be met any more, so the 3 runs were not paid for and no blind labelling was done.
The one step gained (h_206, arogenate + oxaloacetate to prephenate + aspartate) is the reverse of the step plants use to make arogenate. That is my own reading and not a blind label.
Over the 8 whole rows: 50 and 45 confirmed steps without, 48 and 47 with. No pathway got better as a whole. Two equal runs differ by up to 5 steps, more than the change does.

Cost: $0.2535 for 37 runs, $0.0035 over the limit of $0.25. The stop is checked before a run, and one run without the change (h_222) cost $0.047 because a model reply ran on to its length limit.

Drawings, confirmed steps only, first run of each side: `h_224_before.svg` and `h_224_after.svg`, `h_206_before.svg` and `h_206_after.svg`. h_224 looks better with the change, 6 steps against 4, but it has one run a side, so that can be chance.
