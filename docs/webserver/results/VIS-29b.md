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
