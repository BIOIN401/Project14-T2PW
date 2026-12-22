# Job 94: a place source is not a step source. Branch slim/fetch-j94, head d42358f6 (base 53459393). No model calls.

## Built
1. lookup/db_place.py: the accession path no longer adds a UniProt evidence line to the step (as job 85 did for EC).
2. lookup/quote_confirm.py: deleted the clause "the step carries UniProt entry X". Only that line fed it (dead code now).
   It also skipped the "matched exactly" test that the next clause applies to the same enzyme.
3. out/drawing.py, vendor/diagram/render.py: the hover text of a step now says "place from <source>".
   Before, only a flag text named it, when not cut. Noted in vendor/__init__.py.
   These two files are outside the brief's list; needed for "the reader must still see it in the drawing".
Lines: t2pw_slim +13 -12, tests +12 -1. Unit: 413 passed, 0 surviving.

## Status changes, all saved rows (106 rows, not hold; 72 steps carried the line)
One step:
- set32 s_omega3 r1, saturated FAs -> MUFAs (stearoyl-CoA desaturase, scope neighbour): stated -> possible.
  My reading: RIGHT to dash. The chemistry is true, but making monounsaturated acids is not part of the omega-3 route.
  PathBank: found 5 -> 5, extra 9 -> 8.
Right turned dashed: 0. Wrong turned dashed: 0. Neighbour-pathway step turned dashed: 1. The change stays.
Quote organism: 4 steps had been confirmed by the line (pb36 5 r13, s_choline r2, r3, s_kdo r1). All 4 stay confirmed
by the next clause (enzyme matched by gene symbol to a UniProt entry of the taxon). None demoted.

## Replay, run() from cache, s_omega3, s_choline, s_kdo, base 53459393 against d42358f6
Only s_omega3 r1 changes status; no place changes. Solid found/extra: 5/8 -> 5/7, 6/6, 4/5 unchanged.
Dashed found/extra: 0/2 -> 0/3, 0/1, 2/2 unchanged.
Step UniProt lines 8, 2, 1 -> 0, 0, 0.
SBML "Place from UniProt": 8 -> 7 (r1 is now possible, so it is left out), 4 -> 4, 4 -> 4.
Drawing hover "place from UniProt": 0 -> present in svg and html on all three. Badge counts unchanged.
s_choline and s_kdo SVGs are identical apart from the new hover text. s_omega3 differs (r1 is dashed).

## Other places that read step evidence
| place | reads the line? | verdict |
|---|---|---|
| checks/off_route.py | yes | fixed at the source |
| lookup/quote_confirm._given | yes | clause deleted |
| build/orient._plain, orient, kegg_promote, kegg_hold, agent copy_of_solid, agent_pick | run before places | no change |
| build/orient.one_way | after places, "every evidence is db" | a database-only step stays so with or without it |
| build/scope.py | UniProt is not matched | no change |
| out/sbml.py, out/drawing.py "database only" | RECORDS has no UniProt | no change |

Same family, reported and NOT changed:
a. A reaction record exempts a quoted neighbour step from off_route, although it says the chemistry exists, not that it
   belongs. Without that exemption 5 more saved steps would dash, all through Rhea (other.py):
   fresh24 222 r5 cardiolipin + H2O -> monolysocardiolipin (ubiquinone);
   fresh24 223 r12 pyruvate -> acetate + CO2 (cardiolipin);
   set32 s_heme r10 succinate -> succinyl-CoA (porphyrin; debatable, it feeds the first step);
   set32 s_shikimate r16 chorismate -> isochorismate, r22 chorismate -> 4-amino-4-deoxychorismate.
   By my reading 4 are neighbour branches and 1 is debatable. Not checked against PathBank or papers.
   The change would be one line in off_route (accept Rhea beside paper). It changes job 46's rule, so it is your call.
b. agent_ground.check_id accepts a loop-cited id when its equation names ONE compound of the step. That line also
   exempts from off_route. 38 quoted steps carry such an id; 0 are kept only by it (loose.py).

## Not tested
- The replays miss one search-loop prompt (agent-3) in each row, in base and new alike, so the loop stops early there.
  Saved and replayed dashed counts differ for that reason. s_choline made one live request (ebi.ac.uk).
- The status count is a static recompute on saved pathway.json (off_route, quote confirm, scope), not a full replay
  of 106 rows.
- I did not look at the pictures; I checked the svg and html text.

## Scripts (bash run.sh <seconds> <label> <script> [args])
meas.py (status changes), full.py base|new set32 4 s_omega3,s_choline,s_kdo, cmp.py, diff.py, loose.py, other.py,
t.sh (unit tests). Replays in C:/t/j94/full/{base,new}.

## Review conditions (verdict: approve with conditions), done. This section replaces what it contradicts above.
C1. The hover now has one place text: "place: from <source>", else "place: from the pathway". The added tip lines are gone.
    Replay of the three rows (hover.py): hovers with a place 16, 24, 5; all name a source; two place texts 0, in svg and html.
C2. checks/off_route.py: paper or Rhea evidence only no longer exempts a neighbour step. KEGG and Reactome still do.
    One literal test with Rhea. Item "a" under "reported and NOT changed" is now done.
    Saved-row recompute (c2.py, 106 rows): 5 steps turn dashed, all quoted, no Rhea-only step.
    fresh24 222 r5, 223 r12, set32 s_heme r10, s_shikimate r16, r22. All neighbours (reviewer checked online).
    None is in the gold. Extra 15->14, 15->14, 11->10, 5->3; found unchanged.
    With s_omega3 r1 the job dashes 6 saved steps: 0 that belong (s_heme r10 is a feeder step), 6 neighbours.
Limits (reviewer): r16 and r22 fall only because chorismate counts as a hub. The recompute is not a full run().
Still open: the badge says "place: from the pathway" for UniProt places; the loop-cited id that names one compound.
Unit: 414 passed, 0 surviving. Three-row replay statuses as above. Scripts added: hover.py, c2.py.

## ERRORS row (text only)
| A74 | A neighbour pathway's step is kept solid because a database line says something other than where the step belongs | job 94 (job 85 review; s_omega3 r1) | db_place wrote a UniProt evidence line for a place on the step, and a Rhea record (chemistry, no pathway) also counted: checks/off_route.py read both as "a database holds this step". quote_confirm read the UniProt line as organism proof | No evidence line for a place source (place_from, note, SBML and hover keep it); dead quote_confirm clause deleted; off_route treats Rhea like the paper, KEGG and Reactome still exempt. 6 saved steps of 106 rows turn dashed, all neighbours, found unchanged | fixed (job 94). Open: a loop-cited id that names one compound still exempts (0 saved steps depend on it) |
