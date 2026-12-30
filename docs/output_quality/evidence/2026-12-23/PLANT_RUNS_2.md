# Plant runs, 2026-12-29: the next 50 rows

A paper batch, not an improvement round. No code was changed. Code `c3ba3332` (frozen copy `C:/t/frz-c3ba`), model gemma-4-31b-it, Arabidopsis thaliana,
name and organism only, 40 searches allowed, a new empty model cache (the database cache is shared). Counts only: **no step was checked for correctness**, and no known list exists for these rows.

- List: CSV rows 202 to 251, chosen by the rule of the 100 new rows in `PLANT_RUNS.md` (`C:/t/plant100/mk2.py`), saved before the first run in `C:/t/plant50/plant50.txt`.
  Every name of an earlier plant batch is left out, so the 14 empty pathways are too, and so are the held-out names. The script compared the held-out names in memory and printed only counts.
  Not checked: the 10 plant names of job 226, because that list is off limits. An overlap with them is possible.
- Drawings: `C:/t/plant50/n2/runs/<row>/pathway.html` (also `pathway.svg`, `overview.svg`, `pathway.sbml`, `description.md`). On this laptop only. The 6 failed rows have none.
- Counts per row, with cost and minutes: `PLANT_RUNS_2_counts.csv`.

## Totals

| | 50 rows |
|---|---|
| Finished | 44 |
| Failed, all because no paper was found | 6 |
| A paper found | 27 rows (16 with at least one full text, the rest abstract only) |
| No paper | 23 rows (the 6 failed, and 17 that finished on databases alone, 12 of them with confirmed reactions) |
| Confirmed reactions | 217 |
| Faded reactions | 238 |
| Rows with no confirmed reaction | 13 (the 6 failed among them) |
| Rows with 1 or 2 confirmed reactions | 9 |
| Of the 37 rows with a confirmed reaction: one piece | 30 |
| Two pieces or more | 7 |
| Confirmed reactions with no location | 41 of 217, in 21 rows |
| Faded reactions with no location | 152 of 238 |
| Cost | $0.356 of the $1 allowed, the dearest row $0.053 |
| Weekly usage after the batch | 60% |

Errors: no crash, no leftover process. hmdb.ca refuses this machine, as it always has, and is not listed per row. Some paper hosts did not answer for single papers
(up to 12 rows for Europe PMC full text, 2 for a PDF host). One model reply was cut short in h_222.

## Read this before using the confirmed count

A high count does not mean the pathway reaches its own molecule. In 7 rows the page itself says that no confirmed step makes the molecule in the title:
h_215, h_218, h_221, h_222, h_229, h_242, h_247. In 9 more the page finds no molecule with the title's name, which can be only a naming difference
(it is in h_237) or a real miss (it is in h_223). The other rows of that group were not all checked.

## Five good ones to open

Chosen by an AI from the counts and the list of confirmed steps. The steps were not checked against a reference.

| Row | Name | Why |
|---|---|---|
| h_237 | Phosphoribosyl formamidocarboxamide | 10 confirmed, one piece, every one with a location, and the title molecule is made (under a longer name) |
| h_231 | Nicotinic acid adenine dinucleotide | 5 confirmed in one chain, all with a location, the title molecule is made |
| h_205 | 5-Hydroxyisourate | 6 confirmed, one piece, all with a location, the title molecule is made; 3 full texts |
| h_206 | Diaminopimelic acid | 6 confirmed in one chain that ends in the title molecule; 1 with no location; abstracts only |
| h_207 | Anthranilic acid | 7 confirmed, one piece, the title molecule is made; 2 full texts. That step is drawn twice, and the map runs on to tryptophan |

## Five weak ones to open

| Row | Name | Why |
|---|---|---|
| h_223 | 5-Hydroxyindole-3-acetic acid | the 5 confirmed steps are the way to tryptophan; the steps that make the title molecule are all faded |
| h_247 | Uroporphyrinogen I | the 10 confirmed steps go by uroporphyrinogen III to heme; the one step that makes the title molecule is faded |
| h_215 | palmitoyl-CoA | 31 confirmed, the most of all, but none makes palmitoyl-CoA; the chain jumps between plastid and mitochondrion at each round |
| h_219 | Maltotetraose | a full text was read, yet 0 confirmed and 10 faded; two entries carry a radioactive label in their name |
| h_241 | S-Acetyldihydrolipoamide | 5 confirmed, none with a location, 2 pieces |

## Every row

Confirmed and faded count reactions, not transports (15 transports, all faded). Pieces: the number the page itself gives for the confirmed steps, 0 when there is none.

| Row | Name | Papers read (full text / abstract only) | Confirmed | Faded | Pieces | No location (confirmed / faded) | Error |
|---|---|---|---|---|---|---|---|
| h_202 | GDP-β-L-fucose biosynthesis | no | 2 | 0 | 1 | 2 / 0 | none |
| h_203 | N-acetyl-L-glutamate biosynthesis | yes (0 / 2) | 4 | 7 | 1 | 0 / 1 | none |
| h_204 | β-D-fructofuranose biosynthesis | no | 0 | 0 | 0 | 0 / 0 | failed: no paper found |
| h_205 | 5-Hydroxyisourate biosynthesis | yes (3 / 0) | 6 | 13 | 1 | 0 / 6 | none |
| h_206 | Diaminopimelic acid biosynthesis | yes (0 / 3) | 6 | 4 | 1 | 1 / 4 | none |
| h_207 | Anthranilic acid biosynthesis | yes (2 / 0) | 7 | 9 | 1 | 1 / 7 | none |
| h_208 | 4-Hydroxyphenylacetaldehyde biosynthesis | yes (0 / 1) | 2 | 2 | 1 | 2 / 2 | none |
| h_209 | 2-amino-6-oxohexanoate biosynthesis | no | 0 | 0 | 0 | 0 / 0 | failed: no paper found |
| h_210 | 3-hydroxybutanoyl-CoA biosynthesis | no | 0 | 0 | 0 | 0 / 0 | failed: no paper found |
| h_211 | NADHX biosynthesis | yes (0 / 1) | 7 | 3 | 2 | 0 / 1 | none |
| h_212 | 3-cyano-L-alanine biosynthesis | no | 1 | 0 | 1 | 1 / 0 | none |
| h_213 | adenylyl-molybdopterin biosynthesis | yes (3 / 0) | 7 | 14 | 1 | 1 / 12 | none |
| h_214 | crotonyl-CoA biosynthesis | no | 2 | 1 | 2 | 2 / 1 | none |
| h_215 | palmitoyl-CoA biosynthesis | yes (0 / 1) | 31 | 2 | 2 | 1 / 2 | none |
| h_216 | Saccharopine biosynthesis | no | 7 | 0 | 1 | 1 / 0 | none |
| h_217 | uridine-5'-phosphate biosynthesis | no | 9 | 0 | 1 | 3 / 0 | none |
| h_218 | Pipecolic acid biosynthesis | yes (2 / 1) | 7 | 27 | 1 | 1 / 13 | none |
| h_219 | Maltotetraose biosynthesis | yes (1 / 1) | 0 | 10 | 0 | 0 / 2 | none |
| h_220 | 2-Hydroxyphenylacetic acid biosynthesis | yes (1 / 0) | 3 | 4 | 1 | 0 / 4 | none |
| h_221 | Maltohexaose biosynthesis | yes (1 / 2) | 4 | 16 | 1 | 0 / 5 | none |
| h_222 | Maltopentaose biosynthesis | yes (2 / 1) | 4 | 18 | 1 | 0 / 9 | none |
| h_223 | 5-Hydroxyindole-3-acetic acid biosynthesis | yes (1 / 0) | 5 | 3 | 1 | 0 / 3 | none |
| h_224 | 4-Aminobutyraldehyde biosynthesis | yes (0 / 2) | 3 | 12 | 2 | 3 / 9 | none |
| h_225 | 3-Mercapto-2-oxopropanoic acid biosynthesis | yes (1 / 2) | 9 | 24 | 1 | 2 / 17 | none |
| h_226 | Uridine triphosphate biosynthesis | yes (0 / 1) | 0 | 3 | 0 | 0 / 3 | none |
| h_227 | Lipoamide biosynthesis | yes (0 / 1) | 4 | 2 | 1 | 4 / 0 | none |
| h_228 | Dihydrolipoamide biosynthesis | yes (0 / 1) | 4 | 2 | 1 | 4 / 1 | none |
| h_229 | dUDP biosynthesis | no | 8 | 4 | 1 | 1 / 4 | none |
| h_230 | Leukotriene B4 biosynthesis | no | 1 | 0 | 1 | 1 / 0 | none |
| h_231 | Nicotinic acid adenine dinucleotide biosynthesis | yes (1 / 2) | 5 | 11 | 1 | 0 / 9 | none |
| h_232 | Deoxyuridine triphosphate biosynthesis | yes (1 / 0) | 12 | 1 | 4 | 0 / 1 | none |
| h_233 | Glutamic acid 5-phosphate biosynthesis | no | 1 | 0 | 1 | 1 / 0 | none |
| h_234 | Pseudouridine 5'-phosphate biosynthesis | no | 1 | 1 | 1 | 0 / 1 | none |
| h_235 | Leukotriene A4 biosynthesis | no | 0 | 1 | 0 | 0 / 1 | none |
| h_236 | Diguanosine tetraphosphate biosynthesis | no | 1 | 0 | 1 | 0 / 0 | none |
| h_237 | Phosphoribosyl formamidocarboxamide biosynthesis | no | 10 | 7 | 1 | 0 / 7 | none |
| h_238 | Thromboxane A2 biosynthesis | no | 0 | 2 | 0 | 0 / 2 | none |
| h_239 | Ribose 1-phosphate biosynthesis | yes (0 / 2) | 3 | 7 | 1 | 2 / 3 | none |
| h_240 | Vanylglycol biosynthesis | no | 0 | 0 | 0 | 0 / 0 | failed: no paper found |
| h_241 | S-Acetyldihydrolipoamide biosynthesis | no | 5 | 0 | 2 | 5 / 0 | none |
| h_242 | dATP biosynthesis | yes (0 / 1) | 10 | 2 | 1 | 0 / 2 | none |
| h_243 | Formamide biosynthesis | no | 0 | 2 | 0 | 0 / 2 | none |
| h_244 | 3,4-Dihydroxymandelic acid biosynthesis | no | 0 | 0 | 0 | 0 / 0 | failed: no paper found |
| h_245 | Aminoacetone biosynthesis | no | 0 | 1 | 0 | 0 / 1 | none |
| h_246 | Coproporphyrinogen I biosynthesis | yes (2 / 0) | 11 | 2 | 2 | 0 / 2 | none |
| h_247 | Uroporphyrinogen I biosynthesis | yes (2 / 0) | 10 | 1 | 1 | 0 / 1 | none |
| h_248 | Acrylyl-CoA biosynthesis | no | 0 | 3 | 0 | 0 / 3 | none |
| h_249 | Itaconyl-CoA biosynthesis | no | 0 | 0 | 0 | 0 / 0 | failed: no paper found |
| h_250 | Formyl-CoA biosynthesis | yes (1 / 0) | 2 | 3 | 1 | 0 / 2 | none |
| h_251 | Carbamic acid biosynthesis | yes (1 / 2) | 3 | 14 | 1 | 2 / 9 | none |
