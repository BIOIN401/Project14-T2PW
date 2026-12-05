# VIS-36: sour-taste t_5 SBML transport (closed, no code: a data question)

Date 2026-12-04/05. Sub-orchestrator SM-R2. Branch `vis/vis36-t5-transport-1204` (base b60a487b). Brief
`C:/t/vis-runs/briefs/R2-2.md`. Closed by the manager as a data question. No code change.

## Finding
SM-B5 reported that the served SBML writes t_5 "OTOP1-mediated H+ permeation" as `s_3_cell -> s_3_cell`, "although the
payload's to-side is cytosol". The exporter is right, and the report mixed up two records. The payload
(`C:/t/vis-pw12-work/show/d1203/sour-taste/final_payload.json`) has two transports with that name:

| payload index | served as | from state | to state | compartment_source |
|---|---|---|---|---|
| `processes.transports[2]` | t_3 | `__auto_state__` | `cytosolic state` (cytosol) | unresolved |
| `processes.transports[4]` | t_5 | `__auto_state__` | `__auto_state__` | unresolved |

`__auto_state__` has subcellular_location "cell". So t_5 is cell -> cell in the data. The cytosol side belongs to t_3,
which is served correctly as `s_3_cell -> s_3_cytosol`. The exporter's t_5 note already says the sides were not stated or
estimated. The implementer found this and the sub-orchestrator re-checked it with
`C:/t/vis-runs/scratch/sm-r2/vis36/orch_check.py`. Writing cytosol on t_5 would invent a side that the data does not give.

## What failed and dead ends
- No tests were run and no regen was done, because there was nothing to change.
- Rule slip (implementer): one `cat > file` heredoc was used for a scratch debug script. It was not a python stdin heredoc, and nothing hung.

## Open questions (PO)
1. **What should a transport show when both sides are unresolved and the same?**
   - (a) Keep today's behaviour: cell -> cell, with the existing "sides not stated" note. Costs nothing.
   - (b) The exporter omits or flags any transport whose two sides are the same unresolved state. This is a small exporter
     change (about 10 lines plus a test). It removes t_5 from the SBML, so it needs a ruling under the no-regression rule.
   - (c) Fix it upstream: the pipeline stage that resolves `__auto_state__` and the unresolved sides. This is a biology path
     (`src/t2pw/pipeline/`), outside this track, and needs a D-xxx ruling and a gold A/B check. It is the real fix.
2. The two transports with the same name, t_3 and t_5, may be a duplicate that extraction produced. That is a biology item for
   the pipeline track.
