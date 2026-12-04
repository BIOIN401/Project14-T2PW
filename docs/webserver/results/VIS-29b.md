# VIS-29b (R5b): restated steps stacked in the drawing

Branch `vis/r5b-variants` (from d84b1a2b), code commit b983015a. Display only; the data is untouched.

## What changed
- `src/t2pw/vision/diagram/variants.py` (new): the grouping rule. `render.build` draws one representative per group and
  stacks the others behind it as cards (`g.vjn`, offset 3 and 6 px, own `data-p`/`data-k`, `data-vof` = representative tag,
  `data-comp`, `data-vs/vp/ve` entity refs, and a tooltip with the exact substrates, products, compartment, enzymes).
  Badge "N variants in data" (dashed, under the step; N = all steps of the group); legend row "stacked step".
- `selfcheck.py`: a stacked card must exist for every reaction key and carry every substrate, product and enzyme ref of its
  reaction and its exact compartment, and the representative must be drawn with the variants badge. Exact-copy path unchanged.
- `uses` (hub detection for local currency copies) now counts drawn steps only.
- CSS: badge and card style. sha pin in `test_reaction_transport_fixture_counts_and_pin`:
  e6d9bc34... -> 01e0a263...; the fixture forms no group, only the inlined CSS changed.
- New `tests/test_vision_variants.py` (grouping, non-grouping, selfcheck catches a damaged card).

## Rule (all must hold between two step classes; a group is a clique)
1. same direction; 2. same compartment or a SYNONYM_FAMILY name (cytoplasm=cytosol); a different compartment never groups;
3. enzymes: equal sets (name tokens, "complex"/"chloroplastic" ignored) or one side states none; two different stated sets never group;
4. substrates and products (currency left out): each side must be similar: per molecule token Jaccard >= 0.6, and paired molecules >= half of the union.
Representative: most enzymes stated, then best connected to the rest of the drawing, then data order.

## Groups formed (representative <- stacked)
- lipid-a: R1 <- R8, R17 (LpxC); R3 <- R10 (LpxH); R4 <- R11 (LpxB); R5 <- R12 (LpxK); R9 <- R2 (LpxD); R13 <- R6 (WaaA, none stated);
  R14 <- R30 (LpxL); R16 <- R23 (LpxA); R25 <- R24 (LpxD). 30 steps -> 21 drawn.
- ceramide: R14 <- R10 (sphingomyelinase vs none stated). furochromone: R2 <- R10 (SdPT; MgCl2 only on the card).
- menaquinone, enterobactin, chlorophyll, coenzyme-a, sour-taste, ent-item6: none (menaquinone 13 -> 11 is the old exact merge).

## Numbers (base1203 -> vis29b-1, auto, 9 pathways x 4 styles)
crossings 70->60, backward 24/118->23/107, overlaps 1/36 (same), selfcheck 36/36, empty 50.8->50.4%, jargon 14->12, truncated 6->4, currency_main 2.
lipid-a auto: width 4145->3313, crossings 17->9, edge length 23630->16513, layout score 215.8->165.5. Full table: evidence/VIS-29b/table.md.
Regressions to know: furochromone crossings 7->9 (auto style now spine; layout score still better 54.2->46.4);
lipid-a edges_through_labels 4->8 (more stacked labels near edges).
Tests: vision diagram + layout + variants, 45 passed, BW_EXIT=0 (log C:/t/vis-runs/logs/vis29b-t2.log).
Eye check: lipid-a, ceramide, furochromone before/after looked clean (badges legible, stacks visible); chlorophyll and enterobactin unchanged (no groups). Pairs in C:/t/vis-runs/out/VIS-29b/.

## Not met / dead ends
- lipid-a is 20 drawn steps (21 in auto count), not about 9: the rest differ in compartment (inner membrane, membrane vs cytoplasm), in substrates (laurate vs lauroyl-ACP) or are composite steps (R7 = R14+R15, R18, R19). Grouping them would contradict the data.
- chlorophyll Mg-chelatase (R8 thylakoid, enzymes "Mg-chelatase, GUN4 complex"; R19 plastid, "Mg-chelatase complex") is NOT grouped: different compartment and different enzyme set. Enterobactin R7 (=R1+R2) is composite, not a variant.
- Molecules only a stacked variant mentions (e.g. MgCl2, UDP-3-0-... spelling) are not drawn as nodes; they are on the card (data attrs and tooltip), hover-only.
- A looser first rule (one side exact) missed R4/R11; relaxed to both sides similar.

## Open questions for the PO
1. Chlorophyll Mg-chelatase once with a badge needs a looser rule: allow nested enzyme sets (one a subset) and plastid containing thylakoid membrane as the same compartment. Cost: a stack member could then name another compartment or an extra enzyme only in its tooltip; risk of also grouping composite steps (LpxL vs LpxL+LpxM). Option B: leave as two steps. Recommend B until a visible compartment/enzyme note on the badge exists.
2. Should variant-only molecules be visible without hover (a small "+ molecules" line under the badge)? Cost: extra clutter on lipid-a.

## Review round 1 (supersedes the rule, groups and numbers above)

Opus review REJECTED the first version: token-similarity grouped different molecules (C10 hydroxydecanoyl vs C14
hydroxymyristoyl acyl chains; 2,3-diacylglucosamine vs its 1-phosphate "lipid X"; "Kdo-lipid A (LpxL product)" vs "Kdo-lipid A"),
so molecules vanished from the drawing, and selfcheck only checked that the renderer had copied refs. PO ruling then fixed the rule.

Changes (commit 646d97e4):
- variants.py rule is now: group only steps with identical substrates, products and enzyme sets, same direction, same compartment
  family AND same cell type, after display-name normalisation (case, punctuation, 0 vs o, whitespace, stereo letters d/r/l/s,
  "alpha"; "beta" kept). A step that lacks or adds a participant or an enzyme is not grouped. No similarity, no subsets.
  Representative = first in data order (no connectivity scoring). Every molecule stays drawn on the representative.
- selfcheck: for every stacked step it re-derives from the IR (never from the card): direction, compartment family and cell type
  equal to the representative's; every substrate, product and enzyme drawn on the representative (edge and node, spelling, in the
  same compartment family); badge present. A card's data-comp no longer counts as a drawn compartment; a stacked step's state is
  excluded from the "compartment represented" check (it is verified through the representative).
- Tests: C10 vs C14, molecule vs its phosphate, another compartment, another product, lacking/adding a participant, enzyme sets
  (identical only), and selfcheck rejects a stack whose molecule the representative does not draw. 48 passed, BW_EXIT=0
  (log C:/t/vis-runs/logs/vis29b-t5.log); sha pin unchanged from round 0 (01e0a263...).

Groups now formed (all 9 pathways), one only:
- lipid-a: R24 <- R25 (LpxD, cytoplasm; both turn UDP-3-O-(R-3-hydroxymyristoyl)-glucosamine into UDP-N2,O3-bis[(R)-3-hydroxymyristoyl]-D-glucosamine; R24 spells the substrate "UDP-3-0-[(R)-3-...]-alpha-D-glucosamine", a pure spelling variant).
No other pathway forms a group (the earlier R3/R10, R4/R11, R5/R12, R9/R2, R13/R6, R14/R30, R16/R23, ceramide R14/R10 and furochromone R2/R10 groups are gone:
each differs in a molecule or enzyme). Exact copies still merge as before (menaquinone 13 -> 11).

Numbers base1203 -> vis29b-2 (auto, 9 x 4 styles): crossings 70->64, backward 24/118->24/117, overlaps 1/36, selfcheck 36/36, empty 50.8->50.9%,
jargon 14, truncated 6->5, currency_main 2. lipid-a: 30 reactions, 29 drawn (28 steps drawn in the model count plus the exact merges), crossings 17->11,
score 215.8->187.9. Honest count: lipid-a does NOT reach ~9 steps; the restated steps differ in molecule, enzyme or compartment, and
the PO ruling is that they stay separate. Targets chlorophyll Mg-chelatase once, ceramide R10/R14, furochromone R2/R10: not met, by the same ruling.
Eye check: lipid-a before/after viewed: only the small R24 stack changed, nothing disappeared. Table: evidence/VIS-29b/table-r1.md, summary-r1.txt;
pair C:/t/vis-runs/out/VIS-29b/lipid-a_auto_r1.png.

Open question kept: if the PO wants the lipid-a pathway to read as ~9 steps, that needs a curation decision on which restated steps are the
same biology (C10 vs C14, lipid X path vs direct, enzyme-less steps); this display layer will not decide it.

## Review round 2 (code 658d02f9)

Blocking findings fixed:
1. variants.py no longer drops stereo or geometry descriptors. Names compare as ORDERED word tuples (locants keep their place), with
   d, l, r, s and alpha held apart as an ordered descriptor tuple. Two names match only if the words are equal and the descriptors
   are equal or one is a subsequence of the other (a name with no descriptor may match one stating one; D vs L, (R) vs (S),
   alpha vs beta never match). (2R)-style forms and beta, cis, trans, e, z stay ordinary words and must match exactly. A class whose
   own copies differ in names is not grouped. selfcheck uses the same key (same_names/spell).
2. selfcheck: each stacked card again has to carry the exact entity refs (data-vs/vp/ve equal the reaction's refs) and the data's
   compartment name (data-comp), as in round 0. On top, re-derived from the IR: the representative and the stacked step match
   one-to-one on substrates, products and enzymes in BOTH directions (the representative draws nothing the stacked step lacks).
   A stacked step's compartment is counted in the "compartment represented" check again (no skip).
Nit: the representative is the variant whose molecules are drawn elsewhere most (fewest orphan nodes), tie to first in data order.
lipid-a now draws R25 as the representative with R24 stacked behind it (cmp_14 is produced by R8/R17).

Tests (tests/test_vision_variants.py): must-not-group pyruvate -> L- vs D-lactate, alanine racemase L->D vs D->L,
(R)- vs (S)-3-hydroxybutanoyl-CoA, 3-methyl-2-oxo vs 2-methyl-3-oxobutanoate, L- vs D-serine, alpha- vs beta-D-glucose; serine
may group with L-serine; selfcheck fails on a D/L stack and on cards with wrong refs or compartment; representative choice.
Run against the round-1 code first: 8 of the 18 tests failed (5 must-not-group cases, D/L selfcheck, wrong-card selfcheck,
representative choice); on the fix all pass. Focused run (diagram, layout, variants): 58 passed, BW_EXIT=0, 0 survivors
(logs vis29b-r2-t2.log). The sha pin did not change.

Groups across the 9 pathways: one (lipid-a, R25 with R24 stacked): R24/R25 still group under the subsequence rule.
Numbers base1203 -> vis29b-3 (auto, 9 x 4): crossings 70->67, backward 24/118->24/117, overlaps 1/36, selfcheck 36/36,
empty 50.8->50.5%, jargon 14, truncated 6->5, currency_main 2. lipid-a crossings 17->14, products 30->29, H 2620->2464.
Eye check lipid-a auto PNG: R25 carries the "2 variants in data" stack, no orphan nodes, nothing missing.
Evidence: summary-r2.txt, table-r2.md. Pair: C:/t/vis-runs/out/VIS-29b/lipid-a_auto_r2.png.

## Manager decision, 2026-12-03: closed, NOT merged

Round-2 review (opus, fresh): **REJECT**. Distinct molecules can still be stacked as "the same step" with selfcheck
passing: (B1) group members are matched only against the first class, so "glucose" chains D-glucose and L-glucose into
one group; (B2) stereo descriptors lose their position ("L-alanyl-D-alanine" ~ "D-alanyl-alanine",
"(R,S)-2,3-butanediol" ~ "(S)-2,3-butanediol"); (B3) case folding collides element symbols and abbreviations
("CO2" ~ "Co2+", "Pi" ~ "PI"). Probe file: `C:/t/vis-runs/scratch/review-VIS-29b/r2_adv.py`.

Decision (manager): stop the name-matching approach and do not merge VIS-29b.
- Three review rounds each found new collisions; repair rounds on a lexical matching rule do not converge.
- The payoff under the strict rule is one stack on the 9 test pathways (lipid-a R24/R25, a spelling variant of the
  same molecule). It does not justify a matcher that can hide a molecule, against the PO goal "nothing drawn may
  contradict the data".
- Exact copies (identical entity references) are already merged by the existing code; that stays.
- Branch `vis/r5b-variants` @ `7cd951e4` is pushed for reference. Useful parts for a later task: the strict
  selfcheck card checks (exact refs, data-comp, two-way) and the adversarial test cases in
  `tests/test_vision_variants.py`.

### Open question for the PO (D8, restated steps)
Making lipid-a read as about 9 steps, chlorophyll's Mg-chelatase once, and the ceramide R10/R14 and furochromone
R2/R10 pairs as one step each needs a decision about which restated steps are the same biology. Options:
1. **Leave them drawn separately** (current). Cost: none. lipid-a stays 30 drawn reactions.
2. **Curation-side merge by entity id**: a curator (or a reviewed rule in the curation layer) marks two compounds as
   the same entity, after which the existing exact-copy merge stacks them. Cost: a biology-track task with its own
   no-regression proof; out of scope for this web track (gate 6).
3. **Display grouping on identifiers only** (ChEBI/KEGG/PubChem equal, never names). Cost: small; only helps when both
   copies carry the same confirmed id, which the lipid-a pair does not.
