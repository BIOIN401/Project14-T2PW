# The 10 plant pathways on the slim code, compared with demo14

Run on the evening of 2026-12-14, one at a time, each from one PubMed id.

- **New:** branch `slim/build-kdfkfd`. Hexadecanoic acid ran at 96ff744b and was redrawn at 54eda2b7 after the drawing fix. The other 9 ran at 54eda2b7.
- **Old:** the demo14 batch (test build cb7e97ea), scored in `docs/output_quality/evidence/2026-12-14/demo14/RESULTS.md` on branch `oq/integration`.
- **Settings:** `SLIM_RAG=on`, the rest at their defaults. Same AI model as before (gemma-4-31b-it).
- **Same papers, three inputs changed:** proline ran as "Proline metabolism", ethanol as "Ethanol fermentation", and benzaldehyde as Petunia x hybrida, its real organism. Differences in those three are not only due to the code.

## Summary

- **10 of 10 finished**, against 8 of 10 before. Threonine and benzaldehyde now give a pathway.
- **About 23 minutes in total**, against about 4 hours 10 minutes.
- **Better:** arginine, benzaldehyde and threonine. **Worse:** ascorbate (clearly), octadecanoic acid and proline (slightly). **About the same:** hexadecanoic acid, sucrose, ethanol and serine.
- **Ascorbate is the main loss:** 1 of 8 route steps, down from 8 of 8. RAG was the cause: a rerun with RAG off got 8 of 8 (see below).
- The new code keeps everything the paper mentions, so most drawings now hold many steps from neighbouring pathways.

"Finished" does not mean good. Sucrose and octadecanoic acid are still weak.

## Results

"Steps right" counts the steps of the pathway itself that have the right molecules and enzyme, as in demo14. Ethanol and serine also show PathBank steps matched / missing / extra, against the same templates as demo14.

| # | Pathway (PMID) | Old | New | What changed | Time old / new |
|---|---|---|---|---|---|
| 1 | Hexadecanoic acid (36762506) | 7 of 7 | **7 of 7** | Same route, now with a separate enzyme for each step. The end product is named only "free fatty acids", and the 16:0-ACP step is not joined to the rest. 11 further rows are other lipid steps | 68 / 3 min |
| 2 | Ascorbate (38300237) | 8 of 8 | **1 of 8, worse** | Only the last step (L-galactono-1,4-lactone to ascorbate) is left. The recycling steps are still there. The wrong transporter from demo14 is gone | 34 / 2 min |
| 3 | Sucrose (38163636) | 1 of 2, weak | **1 of 2, still weak** | Same two steps. The last one again names SPS instead of the phosphatase, but **the paper itself says SPS**, so this is the paper's slip and not ours. 15 further rows on starch breakdown and carbon metabolism | 18 / 3 min |
| 4 | Octadecanoic acid (32425958) | 3 of 6, weak | **weak, slightly worse** | Octadecanoic acid is still missing. The whole synthesis is now one row (acetyl-CoA to "FAs"), so the KASI and KASII steps are lost, although the paper describes them. The wrong KASIII and ACC rows are gone. The rest is desaturation and membrane lipids | 18 / 3 min |
| 5 | Arginine (26284079) | 9 of 10 | **10 of 10, better** | The missing N-acetylglutamate-5-phosphate is back, and no row is repeated. 10 further rows cover breakdown and polyamines; one is wrong (putrescine straight to spermine) | 50 / 3 min |
| 6 | Proline (31872123) | 7 of 7, 7 repeats | **6 of 7, 3 repeats** | Cleaner, but the first step (glutamate to glutamyl phosphate) names the wrong enzyme. P5C appears twice because of a misspelling ("carboxlyate"). Both transports were lost | 13 / 2 min |
| 7 | Benzaldehyde (35292635) | refused | **right, new** | The full route: phenylalanine, cinnamic acid, cinnamoyl-CoA, benzoyl-CoA, benzaldehyde. The middle two reactions share one row. One side step is wrong (see bug 3) | 14 / 2 min |
| 8 | Ethanol (30861072) | 2/17/0 | **2/17/3** | Both ethanol steps right, with by-products from Rhea. The extras are lactate, acetic acid and malate. Enzymes are now general names (pyruvate decarboxylase) instead of PDC1, PDC2 and ADH1 | 17 / 1 min |
| 9 | Serine (28615699) | 3/5/0 | **3/5/8** | All 3 synthesis steps right. The 8 extras are cysteine, the methionine cycle and photorespiration; four of them have no enzyme | 17 / 2 min |
| 10 | Threonine (19455135) | failed | **2 of 5, new** | All 5 enzymes are there in the right order, but the two molecules after aspartate (aspartyl phosphate and its semialdehyde) are swapped, which makes the first 3 steps wrong. The sentences cited for those steps do not state them | 1 / 2 min |

All ten have a drawing and an SBML. Each drawing has the same number of reactions as the data. Steps marked "possible" are drawn but left out of the SBML, by design.

## Why ascorbate got worse

The new RAG only acts on papers longer than 12,000 words. Ascorbate, at 13,258 words, was the only one, so **RAG changed nothing in the other 9 runs**.

There it kept 5,661 words and dropped the rest. The passages naming mannose 6-phosphate, mannose 1-phosphate and L-galactose 1-phosphate were among those dropped, so the AI never saw them.

**Rerun with `SLIM_RAG=off`: 8 of 8 route steps**, each with the right enzyme, in under 3 minutes. It is one run, but it got back exactly the steps whose passages had been cut. Two problems remain: L-galactose 1-phosphate appears under two names, so steps 5 and 6 do not join, and five of the eight steps have no location. The files are in `02-ascorbate-biosynthesis-rag-off`. RAG stays on by the product owner's decision.

## Bugs and gaps seen

1. **RAG cuts out route steps** from long papers (ascorbate). Splitting the paper into two parts, which is what happens with RAG off, would keep the whole text.
2. **ATP is added twice** to the first hexadecanoic acid step: the paper's ATP had no id, so Rhea's was not recognised as the same molecule. Common molecules such as ATP, NADPH and acetyl-CoA get no ChEBI id because two entries match.
3. **A Rhea reaction was attached to the wrong enzyme.** Benzoyl-CoA to benzoic acid is a simple split with water, but it was completed as the ATP-making reverse of a different enzyme's reaction (RHEA:10132).
4. **Fewer by-products from Rhea.** Arginine, ascorbate and serine had them in demo14; now the main steps of all three have none.
5. **HMDB refused every lookup** (403), so those checks say "unknown". For hexadecanoic acid the PathBank database check is also unknown, because it ran before that package was installed.
6. **Off-pathway steps are not separated** from the pathway asked for.
7. Transports without a named cargo are dropped, with a note (arginine, proline, hexadecanoic acid).
8. `t2pw_slim config` prints the last four characters of each secret, although the README says it never prints one.
9. Every `pathway.json` stores the NCBI email and the PathBank database address, port and user name in its run settings. They should not be in a file meant for sharing.

## What I would do next

1. Make RAG keep the passages that state the route, or only use it on papers too long to split.
2. Fix bugs 2 and 3 before showing Rhea by-products to anyone.

I scored these from the data, in one pass, and did not look at the drawings as images. **Open each one before showing it.** Identical runs can differ, so a one-step difference between old and new may be chance.

## Files

One folder per pathway beside this file, each with `pathway.json`, `pathway.sbml`, `pathway.svg` and `pathway.html`. The email and database settings are blanked in these copies; nothing else was changed.
