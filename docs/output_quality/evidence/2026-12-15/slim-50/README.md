# Plant pathways on the slim code: 43 runs, 2026-12-15

Each pathway was built from one paper with the slim code (branch `slim/build-kdfkfd` at 8a8ed13e, RAG on). 35 of the 43 runs gave a drawing.

- **22** include the requested molecule.
- **13** finished, but the requested molecule is missing.
- **8** failed. For all 8, only the abstract of the paper could be read.

The check was on names and steps only. These runs have not been fully scored, and a drawing here is not a statement that every step is right. The list keeps its original numbering, so some numbers are skipped. "Steps" counts reactions and transports, including those the paper calls possible.

| # | Pathway | Organism | Paper | What was read | Steps | Result |
|---|---|---|---|---|---|---|
| 1 | [Hexadecanoic acid biosynthesis](#run-1) | *Arabidopsis thaliana* | [36762506](https://pubmed.ncbi.nlm.nih.gov/36762506/) | full text | 19 | includes the requested molecule |
| 2 | [Ascorbate biosynthesis](#run-2) | *Arabidopsis thaliana* | [38300237](https://pubmed.ncbi.nlm.nih.gov/38300237/) | full text | 28 | includes the requested molecule |
| 3 | [Sucrose biosynthesis](#run-3) | *Arabidopsis thaliana* | [38163636](https://pubmed.ncbi.nlm.nih.gov/38163636/) | full text | 22 | includes the requested molecule |
| 4 | [Octadecanoic acid biosynthesis](#run-4) | *Arabidopsis thaliana* | [32425958](https://pubmed.ncbi.nlm.nih.gov/32425958/) | full text | 29 | requested molecule is missing |
| 5 | [Arginine biosynthesis](#run-5) | *Arabidopsis thaliana* | [26284079](https://pubmed.ncbi.nlm.nih.gov/26284079/) | full text | 25 | includes the requested molecule |
| 6 | [Proline biosynthesis](#run-6) | *Arabidopsis thaliana* | [31872123](https://pubmed.ncbi.nlm.nih.gov/31872123/) | full text | 8 | includes the requested molecule |
| 7 | [Benzaldehyde biosynthesis](#run-7) | *Petunia x hybrida* | [35292635](https://pubmed.ncbi.nlm.nih.gov/35292635/) | full text | 15 | includes the requested molecule |
| 8 | [Ethanol fermentation](#run-8) | *Arabidopsis thaliana* | [30861072](https://pubmed.ncbi.nlm.nih.gov/30861072/) | full text | 6 | includes the requested molecule |
| 9 | [Serine biosynthesis](#run-9) | *Arabidopsis thaliana* | [28615699](https://pubmed.ncbi.nlm.nih.gov/28615699/) | full text | 14 | includes the requested molecule |
| 10 | [Threonine biosynthesis](#run-10) | *Arabidopsis thaliana* | [19455135](https://pubmed.ncbi.nlm.nih.gov/19455135/) | full text | 15 | includes the requested molecule |
| 11 | [Tetradecanoic acid biosynthesis](#run-11) | *Camelina sativa* | [25969557](https://pubmed.ncbi.nlm.nih.gov/25969557/) | full text | 7 | requested molecule is missing |
| 12 | Histidine biosynthesis | *Arabidopsis thaliana* | [22303266](https://pubmed.ncbi.nlm.nih.gov/22303266/) | abstract only | - | failed, no steps found |
| 13 | [Palmitoleic acid biosynthesis](#run-13) | *Arabidopsis thaliana* | [27681170](https://pubmed.ncbi.nlm.nih.gov/27681170/) | abstract only | 1 | requested molecule is missing |
| 14 | [Dodecanoic acid biosynthesis](#run-14) | *Camelina sativa* | [28212406](https://pubmed.ncbi.nlm.nih.gov/28212406/) | full text | 10 | includes the requested molecule |
| 15 | [Acetaldehyde biosynthesis](#run-15) | *Arabidopsis thaliana* | [12805625](https://pubmed.ncbi.nlm.nih.gov/12805625/) | abstract only | 1 | includes the requested molecule |
| 16 | [Aminobutyric acid biosynthesis](#run-16) | *Arabidopsis thaliana* | [26106401](https://pubmed.ncbi.nlm.nih.gov/26106401/) | full text | 10 | includes the requested molecule |
| 17 | [Decanoic acid biosynthesis](#run-17) | *Camelina sativa* | [25969557](https://pubmed.ncbi.nlm.nih.gov/25969557/) | full text | 10 | requested molecule is missing |
| 19 | [Methylbutanal biosynthesis](#run-19) | *Cucumis melo* | [20065117](https://pubmed.ncbi.nlm.nih.gov/20065117/) | full text | 16 | requested molecule is missing |
| 20 | Tryptophan biosynthesis | *Arabidopsis thaliana* | [22303258](https://pubmed.ncbi.nlm.nih.gov/22303258/) | abstract only | - | failed, no steps found |
| 21 | [Asparagine biosynthesis](#run-21) | *Arabidopsis thaliana* | [7846154](https://pubmed.ncbi.nlm.nih.gov/7846154/) | abstract only | 1 | includes the requested molecule |
| 22 | [Lysine biosynthesis](#run-22) | *Arabidopsis thaliana* | [16361515](https://pubmed.ncbi.nlm.nih.gov/16361515/) | abstract only | 1 | requested molecule is missing |
| 23 | Glycerol biosynthesis | *Arabidopsis thaliana* | [16415206](https://pubmed.ncbi.nlm.nih.gov/16415206/) | abstract only | - | failed, no steps found |
| 24 | [Glucitol biosynthesis](#run-24) | *Malus domestica* | [30510767](https://pubmed.ncbi.nlm.nih.gov/30510767/) | full text | 18 | includes the requested molecule |
| 25 | [Melatonin biosynthesis](#run-25) | *Oryza sativa* | [34249052](https://pubmed.ncbi.nlm.nih.gov/34249052/) | full text | 15 | includes the requested molecule |
| 26 | [1H-Indole-3-acetic acid biosynthesis](#run-26) | *Arabidopsis thaliana* | [22025724](https://pubmed.ncbi.nlm.nih.gov/22025724/) | abstract only | 2 | includes the requested molecule |
| 28 | [Isopentyl alcohol biosynthesis](#run-28) | *Cucumis melo* | [20065117](https://pubmed.ncbi.nlm.nih.gov/20065117/) | full text | 8 | requested molecule is missing |
| 29 | [Benzyl alcohol biosynthesis](#run-29) | *Petunia x hybrida* | [42443198](https://pubmed.ncbi.nlm.nih.gov/42443198/) | full text | 17 | includes the requested molecule |
| 30 | [Methyl-1-propanol biosynthesis](#run-30) | *Cucumis melo* | [20065117](https://pubmed.ncbi.nlm.nih.gov/20065117/) | full text | 11 | requested molecule is missing |
| 31 | [Oxalic acid biosynthesis](#run-31) | *Oryza sativa* | [20194922](https://pubmed.ncbi.nlm.nih.gov/20194922/) | abstract only | 4 | includes the requested molecule |
| 32 | [Phenylacetaldehyde biosynthesis](#run-32) | *Petunia x hybrida* | [16766535](https://pubmed.ncbi.nlm.nih.gov/16766535/) | abstract only | 1 | includes the requested molecule |
| 33 | [Methyl-1-butanol biosynthesis](#run-33) | *Cucumis melo* | [20065117](https://pubmed.ncbi.nlm.nih.gov/20065117/) | full text | 11 | requested molecule is missing |
| 34 | [Methylpropanal biosynthesis](#run-34) | *Cucumis melo* | [20065117](https://pubmed.ncbi.nlm.nih.gov/20065117/) | full text | 13 | requested molecule is missing |
| 35 | [(4-Hydroxyphenyl)ethanol biosynthesis](#run-35) | *Rhodiola rosea* | [29277428](https://pubmed.ncbi.nlm.nih.gov/29277428/) | abstract only | 3 | includes the requested molecule |
| 36 | Pantothenate biosynthesis | *Arabidopsis thaliana* | [14675432](https://pubmed.ncbi.nlm.nih.gov/14675432/) | abstract only | - | failed, no steps found |
| 38 | [Phenylethanol biosynthesis](#run-38) | *Solanum lycopersicum* | [16698923](https://pubmed.ncbi.nlm.nih.gov/16698923/) | abstract only | 2 | requested molecule is missing |
| 39 | [Nicotinic acid biosynthesis](#run-39) | *Arabidopsis thaliana* | [16698895](https://pubmed.ncbi.nlm.nih.gov/16698895/) | abstract only | 2 | requested molecule is missing |
| 40 | Pyridoxine biosynthesis | *Arabidopsis thaliana* | [16157873](https://pubmed.ncbi.nlm.nih.gov/16157873/) | abstract only | - | failed, no steps found |
| 41 | [Butyl acetate biosynthesis](#run-41) | *Malus domestica* | [15955071](https://pubmed.ncbi.nlm.nih.gov/15955071/) | abstract only | 2 | requested molecule is missing |
| 42 | [Indole biosynthesis](#run-42) | *Zea mays* | [11106389](https://pubmed.ncbi.nlm.nih.gov/11106389/) | abstract only | 1 | includes the requested molecule |
| 43 | Glutathione biosynthesis | *Arabidopsis thaliana* | [22303267](https://pubmed.ncbi.nlm.nih.gov/22303267/) | abstract only | - | failed, no steps found |
| 44 | [Phenylethylamine biosynthesis](#run-44) | *Solanum lycopersicum* | [16698923](https://pubmed.ncbi.nlm.nih.gov/16698923/) | abstract only | 2 | includes the requested molecule |
| 47 | Adenosine biosynthesis | *Arabidopsis thaliana* | [22303196](https://pubmed.ncbi.nlm.nih.gov/22303196/) | abstract only | - | failed, no steps found |
| 50 | Aminolevulinic acid biosynthesis | *Arabidopsis thaliana* | [22303270](https://pubmed.ncbi.nlm.nih.gov/22303270/) | abstract only | - | failed, no steps found |

## Drawings

Select a picture to see it full size.

<a id="run-1"></a>

### 1. Hexadecanoic acid biosynthesis

*Arabidopsis thaliana*, PMID [36762506](https://pubmed.ncbi.nlm.nih.gov/36762506/), full text, 19 steps, includes the requested molecule. [SVG](svg/01-hexadecanoic-acid-biosynthesis.svg)

[![Hexadecanoic acid biosynthesis](images/01-hexadecanoic-acid-biosynthesis.png)](images/01-hexadecanoic-acid-biosynthesis.png)

<a id="run-2"></a>

### 2. Ascorbate biosynthesis

*Arabidopsis thaliana*, PMID [38300237](https://pubmed.ncbi.nlm.nih.gov/38300237/), full text, 28 steps, includes the requested molecule. [SVG](svg/02-ascorbate-biosynthesis.svg)

[![Ascorbate biosynthesis](images/02-ascorbate-biosynthesis.png)](images/02-ascorbate-biosynthesis.png)

<a id="run-3"></a>

### 3. Sucrose biosynthesis

*Arabidopsis thaliana*, PMID [38163636](https://pubmed.ncbi.nlm.nih.gov/38163636/), full text, 22 steps, includes the requested molecule. [SVG](svg/03-sucrose-biosynthesis.svg)

[![Sucrose biosynthesis](images/03-sucrose-biosynthesis.png)](images/03-sucrose-biosynthesis.png)

<a id="run-4"></a>

### 4. Octadecanoic acid biosynthesis

*Arabidopsis thaliana*, PMID [32425958](https://pubmed.ncbi.nlm.nih.gov/32425958/), full text, 29 steps, requested molecule is missing. [SVG](svg/04-octadecanoic-acid-biosynthesis.svg)

[![Octadecanoic acid biosynthesis](images/04-octadecanoic-acid-biosynthesis.png)](images/04-octadecanoic-acid-biosynthesis.png)

<a id="run-5"></a>

### 5. Arginine biosynthesis

*Arabidopsis thaliana*, PMID [26284079](https://pubmed.ncbi.nlm.nih.gov/26284079/), full text, 25 steps, includes the requested molecule. [SVG](svg/05-arginine-biosynthesis.svg)

[![Arginine biosynthesis](images/05-arginine-biosynthesis.png)](images/05-arginine-biosynthesis.png)

<a id="run-6"></a>

### 6. Proline biosynthesis

*Arabidopsis thaliana*, PMID [31872123](https://pubmed.ncbi.nlm.nih.gov/31872123/), full text, 8 steps, includes the requested molecule. [SVG](svg/06-proline-biosynthesis.svg)

[![Proline biosynthesis](images/06-proline-biosynthesis.png)](images/06-proline-biosynthesis.png)

<a id="run-7"></a>

### 7. Benzaldehyde biosynthesis

*Petunia x hybrida*, PMID [35292635](https://pubmed.ncbi.nlm.nih.gov/35292635/), full text, 15 steps, includes the requested molecule. [SVG](svg/07-benzaldehyde-biosynthesis.svg)

[![Benzaldehyde biosynthesis](images/07-benzaldehyde-biosynthesis.png)](images/07-benzaldehyde-biosynthesis.png)

<a id="run-8"></a>

### 8. Ethanol fermentation

*Arabidopsis thaliana*, PMID [30861072](https://pubmed.ncbi.nlm.nih.gov/30861072/), full text, 6 steps, includes the requested molecule. [SVG](svg/08-ethanol-fermentation.svg)

[![Ethanol fermentation](images/08-ethanol-fermentation.png)](images/08-ethanol-fermentation.png)

<a id="run-9"></a>

### 9. Serine biosynthesis

*Arabidopsis thaliana*, PMID [28615699](https://pubmed.ncbi.nlm.nih.gov/28615699/), full text, 14 steps, includes the requested molecule. [SVG](svg/09-serine-biosynthesis.svg)

[![Serine biosynthesis](images/09-serine-biosynthesis.png)](images/09-serine-biosynthesis.png)

<a id="run-10"></a>

### 10. Threonine biosynthesis

*Arabidopsis thaliana*, PMID [19455135](https://pubmed.ncbi.nlm.nih.gov/19455135/), full text, 15 steps, includes the requested molecule. [SVG](svg/10-threonine-biosynthesis.svg)

[![Threonine biosynthesis](images/10-threonine-biosynthesis.png)](images/10-threonine-biosynthesis.png)

<a id="run-11"></a>

### 11. Tetradecanoic acid biosynthesis

*Camelina sativa*, PMID [25969557](https://pubmed.ncbi.nlm.nih.gov/25969557/), full text, 7 steps, requested molecule is missing. [SVG](svg/11-tetradecanoic-acid-biosynthesis.svg)

[![Tetradecanoic acid biosynthesis](images/11-tetradecanoic-acid-biosynthesis.png)](images/11-tetradecanoic-acid-biosynthesis.png)

<a id="run-13"></a>

### 13. Palmitoleic acid biosynthesis

*Arabidopsis thaliana*, PMID [27681170](https://pubmed.ncbi.nlm.nih.gov/27681170/), abstract only, 1 steps, requested molecule is missing. [SVG](svg/13-palmitoleic-acid-biosynthesis.svg)

[![Palmitoleic acid biosynthesis](images/13-palmitoleic-acid-biosynthesis.png)](images/13-palmitoleic-acid-biosynthesis.png)

<a id="run-14"></a>

### 14. Dodecanoic acid biosynthesis

*Camelina sativa*, PMID [28212406](https://pubmed.ncbi.nlm.nih.gov/28212406/), full text, 10 steps, includes the requested molecule. [SVG](svg/14-dodecanoic-acid-biosynthesis.svg)

[![Dodecanoic acid biosynthesis](images/14-dodecanoic-acid-biosynthesis.png)](images/14-dodecanoic-acid-biosynthesis.png)

<a id="run-15"></a>

### 15. Acetaldehyde biosynthesis

*Arabidopsis thaliana*, PMID [12805625](https://pubmed.ncbi.nlm.nih.gov/12805625/), abstract only, 1 steps, includes the requested molecule. [SVG](svg/15-acetaldehyde-biosynthesis.svg)

[![Acetaldehyde biosynthesis](images/15-acetaldehyde-biosynthesis.png)](images/15-acetaldehyde-biosynthesis.png)

<a id="run-16"></a>

### 16. Aminobutyric acid biosynthesis

*Arabidopsis thaliana*, PMID [26106401](https://pubmed.ncbi.nlm.nih.gov/26106401/), full text, 10 steps, includes the requested molecule. [SVG](svg/16-aminobutyric-acid-biosynthesis.svg)

[![Aminobutyric acid biosynthesis](images/16-aminobutyric-acid-biosynthesis.png)](images/16-aminobutyric-acid-biosynthesis.png)

<a id="run-17"></a>

### 17. Decanoic acid biosynthesis

*Camelina sativa*, PMID [25969557](https://pubmed.ncbi.nlm.nih.gov/25969557/), full text, 10 steps, requested molecule is missing. [SVG](svg/17-decanoic-acid-biosynthesis.svg)

[![Decanoic acid biosynthesis](images/17-decanoic-acid-biosynthesis.png)](images/17-decanoic-acid-biosynthesis.png)

<a id="run-19"></a>

### 19. Methylbutanal biosynthesis

*Cucumis melo*, PMID [20065117](https://pubmed.ncbi.nlm.nih.gov/20065117/), full text, 16 steps, requested molecule is missing. [SVG](svg/19-methylbutanal-biosynthesis.svg)

[![Methylbutanal biosynthesis](images/19-methylbutanal-biosynthesis.png)](images/19-methylbutanal-biosynthesis.png)

<a id="run-21"></a>

### 21. Asparagine biosynthesis

*Arabidopsis thaliana*, PMID [7846154](https://pubmed.ncbi.nlm.nih.gov/7846154/), abstract only, 1 steps, includes the requested molecule. [SVG](svg/21-asparagine-biosynthesis.svg)

[![Asparagine biosynthesis](images/21-asparagine-biosynthesis.png)](images/21-asparagine-biosynthesis.png)

<a id="run-22"></a>

### 22. Lysine biosynthesis

*Arabidopsis thaliana*, PMID [16361515](https://pubmed.ncbi.nlm.nih.gov/16361515/), abstract only, 1 steps, requested molecule is missing. [SVG](svg/22-lysine-biosynthesis.svg)

[![Lysine biosynthesis](images/22-lysine-biosynthesis.png)](images/22-lysine-biosynthesis.png)

<a id="run-24"></a>

### 24. Glucitol biosynthesis

*Malus domestica*, PMID [30510767](https://pubmed.ncbi.nlm.nih.gov/30510767/), full text, 18 steps, includes the requested molecule. [SVG](svg/24-glucitol-biosynthesis.svg)

[![Glucitol biosynthesis](images/24-glucitol-biosynthesis.png)](images/24-glucitol-biosynthesis.png)

<a id="run-25"></a>

### 25. Melatonin biosynthesis

*Oryza sativa*, PMID [34249052](https://pubmed.ncbi.nlm.nih.gov/34249052/), full text, 15 steps, includes the requested molecule. [SVG](svg/25-melatonin-biosynthesis.svg)

[![Melatonin biosynthesis](images/25-melatonin-biosynthesis.png)](images/25-melatonin-biosynthesis.png)

<a id="run-26"></a>

### 26. 1H-Indole-3-acetic acid biosynthesis

*Arabidopsis thaliana*, PMID [22025724](https://pubmed.ncbi.nlm.nih.gov/22025724/), abstract only, 2 steps, includes the requested molecule. [SVG](svg/26-1h-indole-3-acetic-acid-biosynthesis.svg)

[![1H-Indole-3-acetic acid biosynthesis](images/26-1h-indole-3-acetic-acid-biosynthesis.png)](images/26-1h-indole-3-acetic-acid-biosynthesis.png)

<a id="run-28"></a>

### 28. Isopentyl alcohol biosynthesis

*Cucumis melo*, PMID [20065117](https://pubmed.ncbi.nlm.nih.gov/20065117/), full text, 8 steps, requested molecule is missing. [SVG](svg/28-isopentyl-alcohol-biosynthesis.svg)

[![Isopentyl alcohol biosynthesis](images/28-isopentyl-alcohol-biosynthesis.png)](images/28-isopentyl-alcohol-biosynthesis.png)

<a id="run-29"></a>

### 29. Benzyl alcohol biosynthesis

*Petunia x hybrida*, PMID [42443198](https://pubmed.ncbi.nlm.nih.gov/42443198/), full text, 17 steps, includes the requested molecule. [SVG](svg/29-benzyl-alcohol-biosynthesis.svg)

[![Benzyl alcohol biosynthesis](images/29-benzyl-alcohol-biosynthesis.png)](images/29-benzyl-alcohol-biosynthesis.png)

<a id="run-30"></a>

### 30. Methyl-1-propanol biosynthesis

*Cucumis melo*, PMID [20065117](https://pubmed.ncbi.nlm.nih.gov/20065117/), full text, 11 steps, requested molecule is missing. [SVG](svg/30-methyl-1-propanol-biosynthesis.svg)

[![Methyl-1-propanol biosynthesis](images/30-methyl-1-propanol-biosynthesis.png)](images/30-methyl-1-propanol-biosynthesis.png)

<a id="run-31"></a>

### 31. Oxalic acid biosynthesis

*Oryza sativa*, PMID [20194922](https://pubmed.ncbi.nlm.nih.gov/20194922/), abstract only, 4 steps, includes the requested molecule. [SVG](svg/31-oxalic-acid-biosynthesis.svg)

[![Oxalic acid biosynthesis](images/31-oxalic-acid-biosynthesis.png)](images/31-oxalic-acid-biosynthesis.png)

<a id="run-32"></a>

### 32. Phenylacetaldehyde biosynthesis

*Petunia x hybrida*, PMID [16766535](https://pubmed.ncbi.nlm.nih.gov/16766535/), abstract only, 1 steps, includes the requested molecule. [SVG](svg/32-phenylacetaldehyde-biosynthesis.svg)

[![Phenylacetaldehyde biosynthesis](images/32-phenylacetaldehyde-biosynthesis.png)](images/32-phenylacetaldehyde-biosynthesis.png)

<a id="run-33"></a>

### 33. Methyl-1-butanol biosynthesis

*Cucumis melo*, PMID [20065117](https://pubmed.ncbi.nlm.nih.gov/20065117/), full text, 11 steps, requested molecule is missing. [SVG](svg/33-methyl-1-butanol-biosynthesis.svg)

[![Methyl-1-butanol biosynthesis](images/33-methyl-1-butanol-biosynthesis.png)](images/33-methyl-1-butanol-biosynthesis.png)

<a id="run-34"></a>

### 34. Methylpropanal biosynthesis

*Cucumis melo*, PMID [20065117](https://pubmed.ncbi.nlm.nih.gov/20065117/), full text, 13 steps, requested molecule is missing. [SVG](svg/34-methylpropanal-biosynthesis.svg)

[![Methylpropanal biosynthesis](images/34-methylpropanal-biosynthesis.png)](images/34-methylpropanal-biosynthesis.png)

<a id="run-35"></a>

### 35. (4-Hydroxyphenyl)ethanol biosynthesis

*Rhodiola rosea*, PMID [29277428](https://pubmed.ncbi.nlm.nih.gov/29277428/), abstract only, 3 steps, includes the requested molecule. [SVG](svg/35-4-hydroxyphenyl-ethanol-biosynthesis.svg)

[![(4-Hydroxyphenyl)ethanol biosynthesis](images/35-4-hydroxyphenyl-ethanol-biosynthesis.png)](images/35-4-hydroxyphenyl-ethanol-biosynthesis.png)

<a id="run-38"></a>

### 38. Phenylethanol biosynthesis

*Solanum lycopersicum*, PMID [16698923](https://pubmed.ncbi.nlm.nih.gov/16698923/), abstract only, 2 steps, requested molecule is missing. [SVG](svg/38-phenylethanol-biosynthesis.svg)

[![Phenylethanol biosynthesis](images/38-phenylethanol-biosynthesis.png)](images/38-phenylethanol-biosynthesis.png)

<a id="run-39"></a>

### 39. Nicotinic acid biosynthesis

*Arabidopsis thaliana*, PMID [16698895](https://pubmed.ncbi.nlm.nih.gov/16698895/), abstract only, 2 steps, requested molecule is missing. [SVG](svg/39-nicotinic-acid-biosynthesis.svg)

[![Nicotinic acid biosynthesis](images/39-nicotinic-acid-biosynthesis.png)](images/39-nicotinic-acid-biosynthesis.png)

<a id="run-41"></a>

### 41. Butyl acetate biosynthesis

*Malus domestica*, PMID [15955071](https://pubmed.ncbi.nlm.nih.gov/15955071/), abstract only, 2 steps, requested molecule is missing. [SVG](svg/41-butyl-acetate-biosynthesis.svg)

[![Butyl acetate biosynthesis](images/41-butyl-acetate-biosynthesis.png)](images/41-butyl-acetate-biosynthesis.png)

<a id="run-42"></a>

### 42. Indole biosynthesis

*Zea mays*, PMID [11106389](https://pubmed.ncbi.nlm.nih.gov/11106389/), abstract only, 1 steps, includes the requested molecule. [SVG](svg/42-indole-biosynthesis.svg)

[![Indole biosynthesis](images/42-indole-biosynthesis.png)](images/42-indole-biosynthesis.png)

<a id="run-44"></a>

### 44. Phenylethylamine biosynthesis

*Solanum lycopersicum*, PMID [16698923](https://pubmed.ncbi.nlm.nih.gov/16698923/), abstract only, 2 steps, includes the requested molecule. [SVG](svg/44-phenylethylamine-biosynthesis.svg)

[![Phenylethylamine biosynthesis](images/44-phenylethylamine-biosynthesis.png)](images/44-phenylethylamine-biosynthesis.png)
