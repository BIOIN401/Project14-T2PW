# Job 67 review: APPROVE WITH CONDITIONS (55911b7e against 6c7d8361)
Measured by me: pb12 found 12 -> 20, extra solid 5 -> 9; the other 54 rows are unchanged. New solid (14): 9 right, 4 real not in PathBank, 1 wrong
(R04173 backwards). Unit tests 358 passed, 0 survivors. Lines: t2pw_slim +33 -8, tests +27 -3. No names or ids in code.
## Condition before merge
1. MEDIUM, `kegg_solid.py:43` (used at `kegg.py:77` and `kegg.py:162`). A name with no kind accepts a title of either kind, so the wrong map goes solid.
   - "Phenylalanine and tyrosine metabolism" takes map00400, the biosynthesis map: E. coli 23 solid steps (base 0), Arabidopsis 23, human 5.
   - "Valine and leucine metabolism", E. coli: takes map00280, the degradation map, 12 solid steps.
   Fix: `_way(name) == _way(title)`. Tried in my script (cond.py): those maps go to 0 solid, all dashed; pb12 stays 20 found, 9 extra.
   Add one literal test for it.
## Findings that do not block
2. MEDIUM, `kegg.py:162-163` against `kegg_solid.py:38`. `own_map` refuses titles with "and", "," or "/"; kegg_own bypasses that, so the weaker match gets
   the stronger status. Human: "Nucleotide sugar metabolism" 0 solid, "Sugar nucleotide metabolism" 32, same map. "Serine and threonine metabolism" 0,
   "Glycine and threonine metabolism" 31, same map. Only pb12 supports the bypass. Record it as a limit in A47.
3. LOW, RESULT.md line 24 is mislabelled. "pb 6 -> 5, s32 20 -> 20" counts rows with no map; some have a module. Neither: pb 5 -> 4, s32 11 -> 11.
4. LOW, RESULT.md line 12: `llm/agent_tools.py:185` reads NAME without `parse_flat`. It is only shown to the model, so no harm.
## Points asked
- kegg_own: set at `kegg.py:163` before it is read at `kegg.py:261`. The use_map leg never sets it. The scout uses its own scratch pathway. There is no
  resume. The one later reader is `make_solid`, spontaneous rule only. Sound.
- One-letter names: 8 KEGG compounds have one (such as A, S, Q, P, C). All keep a full name. No replayed row changes apart from pb12.
- Between check: pb12 loses only enolase (R00658), not in gold; the map gives R08572 back. The frame alone, on an empty pathway, finds the
  same 20, and every step the saved m58 and ck66 runs found is in it. So no hidden loss in found steps. Later stages were not rerun.
- Part A changes no pick on the 55 rows. Keep it: B uses `read_map`.
## Job 65 audit: totals hold, two labels do not
- 179 + 56 absent recounted. I checked all 44 "no map read" and all 17 "wrong way" steps.
- "No map read": all 44 are absent and no map was read. pb13 (2) and urea (1) did read a module. The headline 16 rows is "no module and no map".
  The reaction id is wrong on 4 (pb12:13, 18, 19; plastoquinol:0). The lever is smaller than 44: about 10 of the 13 scored steps sit on maps for another
  subject, and pb3:1 (R08549) is only on overview maps.
- "Wrong way": 16 of 17. pb9:34 is wrong: our R01360 (HMG-CoA lyase) runs the right way; gold is the synthase. So 14 solid, not 15.
## Next
Run live row 12 once after the fix; the replay cannot show the paper search or the search loop.
