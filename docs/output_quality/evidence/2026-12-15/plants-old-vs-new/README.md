# Ten plant pathways: old build and new slim code

Each pathway was built from one paper, once with the old build (2026-12-14, code cb7e97ea) and once with the new slim code (same evening, branch `slim/build-kdfkfd`). Both used the same AI model.

- **Finished:** 10 of 10 with the new code, 8 of 10 with the old build.
- **Time:** about 23 minutes in total, against about 4 hours 10 minutes.
- **Better:** arginine, benzaldehyde and threonine.
- **Worse:** ascorbate clearly, octadecanoic acid and proline slightly. Ascorbate was run again with RAG off and got all 8 steps back.
- **Still weak in both:** sucrose and octadecanoic acid.

Scores count the steps of the pathway itself that have the right molecules and enzyme. They come from one read of the data, and identical runs can differ, so a one-step difference may be chance.

| # | Pathway | Paper | Old | New | What changed |
|---|---|---|---|---|---|
| 1 | Hexadecanoic acid | [36762506](https://pubmed.ncbi.nlm.nih.gov/36762506/) | 7 of 7 | 7 of 7 | Same route, now with a separate enzyme for each step. The end product is named only "free fatty acids". |
| 2 | Ascorbate | [38300237](https://pubmed.ncbi.nlm.nih.gov/38300237/) | 8 of 8 | **1 of 8, worse** | Only the last step is left. The new code's RAG cut the paper from 13,258 to 5,661 words before the AI read it. **With RAG off: 8 of 8.** |
| 3 | Sucrose | [38163636](https://pubmed.ncbi.nlm.nih.gov/38163636/) | 1 of 2, weak | 1 of 2, weak | Same two steps. The last one names the wrong enzyme, as the paper itself does. |
| 4 | Octadecanoic acid | [32425958](https://pubmed.ncbi.nlm.nih.gov/32425958/) | 3 of 6, weak | weak, slightly worse | Octadecanoic acid itself is missing from both. The new run puts the whole synthesis in one step. |
| 5 | Arginine | [26284079](https://pubmed.ncbi.nlm.nih.gov/26284079/) | 9 of 10 | **10 of 10, better** | The complete route, with no repeated steps. |
| 6 | Proline | [31872123](https://pubmed.ncbi.nlm.nih.gov/31872123/) | 7 of 7, with 7 repeats | 6 of 7, with 3 repeats | Cleaner, but the first step names the wrong enzyme. |
| 7 | Benzaldehyde | [35292635](https://pubmed.ncbi.nlm.nih.gov/35292635/) | refused | **full route, new** | The old run asked for Arabidopsis and the paper is on Petunia. The new run asked for Petunia. |
| 8 | Ethanol | [30861072](https://pubmed.ncbi.nlm.nih.gov/30861072/) | 2 of 2 | 2 of 2 | Both steps right. The new run also shows lactate, acetic acid and malate. |
| 9 | Serine | [28615699](https://pubmed.ncbi.nlm.nih.gov/28615699/) | 3 of 3 | 3 of 3 | All three steps right. The new run adds 8 steps from neighbouring pathways. |
| 10 | Threonine | [19455135](https://pubmed.ncbi.nlm.nih.gov/19455135/) | failed | **2 of 5, new** | The right enzymes in the right order, but two molecules are swapped, which makes the first 3 steps wrong. |

Full scoring and the bugs found: [new code against old build](../slim-plants/RESULTS.md) and [old build](RESULTS-old-build.md).

## Drawings

Select a picture to see it full size.

### 1. Hexadecanoic acid

**Old build: 7 of 7** ([files](old/01-hexadecanoic-acid-biosynthesis))

[![Hexadecanoic acid, old build](images/01-hexadecanoic-acid-biosynthesis-old.png)](images/01-hexadecanoic-acid-biosynthesis-old.png)

**New code: 7 of 7** ([files](../slim-plants/01-hexadecanoic-acid-biosynthesis))

[![Hexadecanoic acid, new code](images/01-hexadecanoic-acid-biosynthesis-new.png)](images/01-hexadecanoic-acid-biosynthesis-new.png)

### 2. Ascorbate

**Old build: 8 of 8** ([files](old/02-ascorbate-biosynthesis))

[![Ascorbate, old build](images/02-ascorbate-biosynthesis-old.png)](images/02-ascorbate-biosynthesis-old.png)

**New code: 1 of 8, worse** ([files](../slim-plants/02-ascorbate-biosynthesis))

[![Ascorbate, new code](images/02-ascorbate-biosynthesis-new.png)](images/02-ascorbate-biosynthesis-new.png)

**New code with RAG off: 8 of 8** ([files](../slim-plants/02-ascorbate-biosynthesis-rag-off))

All 8 steps are there with the right enzymes, but the drawing is hard to follow. One molecule, L-galactose 1-phosphate, appears under two names, so steps 5 and 6 do not join, and the run gave no location for five of the steps.

[![Ascorbate, new code with RAG off](images/02-ascorbate-biosynthesis-new-rag-off.png)](images/02-ascorbate-biosynthesis-new-rag-off.png)

### 3. Sucrose

**Old build: 1 of 2, weak** ([files](old/03-sucrose-biosynthesis))

[![Sucrose, old build](images/03-sucrose-biosynthesis-old.png)](images/03-sucrose-biosynthesis-old.png)

**New code: 1 of 2, weak** ([files](../slim-plants/03-sucrose-biosynthesis))

[![Sucrose, new code](images/03-sucrose-biosynthesis-new.png)](images/03-sucrose-biosynthesis-new.png)

### 4. Octadecanoic acid

**Old build: 3 of 6, weak** ([files](old/04-octadecanoic-acid-biosynthesis))

[![Octadecanoic acid, old build](images/04-octadecanoic-acid-biosynthesis-old.png)](images/04-octadecanoic-acid-biosynthesis-old.png)

**New code: weak, slightly worse** ([files](../slim-plants/04-octadecanoic-acid-biosynthesis))

[![Octadecanoic acid, new code](images/04-octadecanoic-acid-biosynthesis-new.png)](images/04-octadecanoic-acid-biosynthesis-new.png)

### 5. Arginine

**Old build: 9 of 10** ([files](old/05-arginine-biosynthesis))

[![Arginine, old build](images/05-arginine-biosynthesis-old.png)](images/05-arginine-biosynthesis-old.png)

**New code: 10 of 10, better** ([files](../slim-plants/05-arginine-biosynthesis))

[![Arginine, new code](images/05-arginine-biosynthesis-new.png)](images/05-arginine-biosynthesis-new.png)

### 6. Proline

**Old build: 7 of 7, with 7 repeats** ([files](old/06-proline-metabolism))

[![Proline, old build](images/06-proline-metabolism-old.png)](images/06-proline-metabolism-old.png)

**New code: 6 of 7, with 3 repeats** ([files](../slim-plants/06-proline-metabolism))

[![Proline, new code](images/06-proline-metabolism-new.png)](images/06-proline-metabolism-new.png)

### 7. Benzaldehyde

**Old build: refused**, so there is no drawing.

**New code: full route, new** ([files](../slim-plants/07-benzaldehyde-biosynthesis))

[![Benzaldehyde, new code](images/07-benzaldehyde-biosynthesis-new.png)](images/07-benzaldehyde-biosynthesis-new.png)

### 8. Ethanol

**Old build: 2 of 2** ([files](old/08-ethanol-fermentation))

[![Ethanol, old build](images/08-ethanol-fermentation-old.png)](images/08-ethanol-fermentation-old.png)

**New code: 2 of 2** ([files](../slim-plants/08-ethanol-fermentation))

[![Ethanol, new code](images/08-ethanol-fermentation-new.png)](images/08-ethanol-fermentation-new.png)

### 9. Serine

**Old build: 3 of 3** ([files](old/09-serine-biosynthesis))

[![Serine, old build](images/09-serine-biosynthesis-old.png)](images/09-serine-biosynthesis-old.png)

**New code: 3 of 3** ([files](../slim-plants/09-serine-biosynthesis))

[![Serine, new code](images/09-serine-biosynthesis-new.png)](images/09-serine-biosynthesis-new.png)

### 10. Threonine

**Old build: failed**, so there is no drawing.

**New code: 2 of 5, new** ([files](../slim-plants/10-threonine-biosynthesis))

[![Threonine, new code](images/10-threonine-biosynthesis-new.png)](images/10-threonine-biosynthesis-new.png)
