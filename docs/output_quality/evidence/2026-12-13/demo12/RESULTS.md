# Overnight demo batch, 2026-12-13/14

The test build (port 8811) ran 12 pathways one at a time, from 23:00 to 02:22.

- **Code:** b82f6f68 on oq/integration, which includes fixes F20-F25.
- **Flags:** CONSOLIDATION, POSSIBLE_STEPS, NCBI_FULLTEXT, RHEA_EXPANSION, RHEA_ANCHORING and ID_REJECT, all on.
- **Inputs:** the 5 reruns use their earlier PMIDs. The other 7 were requested by pathway name alone, for human.
- **Result:** 6 passed and 6 failed. None hung. All 6 passes were drawn by the server, not the backup renderer.

The files are in this folder: an svg, an html page and an sbml for each pass, and a .txt note for each failure. `index.html` lists them all. The full detail for every pathway is in `DETAIL.md`.

## Results

PathBank step matches count synonyms and lumped steps, using the same method as the check9 report.

| # | Pathway | Result | Why | PathBank matched / missing / extra | Rhea | Drawing |
|---|---|---|---|---|---|---|
| 1 | Shikimate (Arabidopsis, PMID 38170905) | pass | | 7/0/3, all 7 PathBank steps. check9 was also 7/0/3, but had lost 5 of 7 enzymes; now every step has one | 2 steps completed, 0 added | server |
| 2 | Catecholamine biosynthesis (human, 31390824) | **fail** | Stage 1 wrote the same molecule twice, as "2-ketoglutarate" and "alpha-ketoglutarate". Both map to oxoglutaric acid, and a guard refuses the merge (`prefreeze_resolution.py:~864`). This is an older guard: the same PMID passed before with one spelling | - | - | none |
| 3 | Abscisic acid (Arabidopsis, 30463231) | **fail** | The post-remap stage gate still refuses a protein with no UniProt id (`stage_contracts.py:320`, UGT71B7). F22 did not convert this gate. The new ID_REJECT flag withheld the protein's id, and the same PMID passed before | - | - | none |
| 4 | Caffeine (human, 22293536) | pass | | 6/6/0, same as before. Correct CYP enzyme on each step | 0 | server |
| 5 | Spermidine/spermine (human, 19603518) | pass | | 4/1/6. Each of the 4 core steps has its own enzyme. Some junk and duplicate rows | 6 steps completed, 0 added | server |
| 6 | Serotonin and melatonin (human, by name) | **fail** | The name search found no open-access full text | - | - | none |
| 7 | Histamine (human, by name) | pass | The paper found was a GATA2 mast-cell paper | 1/16/0 against PW000043, 1 step, no enzyme | 1 step completed | server |
| 8 | Creatine (human, by name) | **fail** | The paper found was a fisetin cancer review, so Stage 1 skipped extraction (`multi_example_review`) | - | - | none |
| 9 | GABA shunt (human, by name) | **fail** | The paper found was a collagen/tumour paper, which yielded 0 reactions | - | - | none |
| 10 | Taurine (human, by name) | pass | The paper found was a supplementation paper | 3/4/0 against PW000038 as one lumped step, no enzyme | 0 | server |
| 11 | Carnitine (human, by name) | pass | The paper found was an SLC25A45 paper | 4/1/1 against PW000016, plus 3 transports | 1 step completed | server |
| 12 | Urea cycle (human, by name) | **fail** | The paper only mentions the cycle, so 0 reactions were extracted | - | - | none |

Rhea expansion (F19) added no steps in any run. The Rhea marks come from anchoring: cofactors and by-products filled in on existing steps.

## Best to show the professor

1. **Shikimate (#1).** All 7 PathBank steps, an enzyme on every step, Rhea-completed cofactors, and a readable drawing. This is the clearest before/after: in check9 5 of the 7 steps had lost their enzyme (fixed by F21).
2. **Spermidine/spermine (#5).** The 4 core steps each have the right enzyme, 6 steps are completed from Rhea, and regulation links are shown. Avoid zooming in on the junk row (pyruvate to alanine) and the duplicate rows.
3. **Caffeine (#4).** The correct CYP enzyme on each demethylation step. The SBML matches the drawing.
4. **Carnitine (#11).** A short, clean run with BBOX1 and the SLC25A45 transport, found from the pathway name alone. Note that the AGAT step belongs to creatine synthesis.
5. Optional: **Histamine (#7).** It is honest, but it is a single step with no enzyme.

The story: from a paper, the reruns give complete, sourced drawings with matching SBML. Runs started from a pathway name alone still pick weak papers (see bug 3).

## New bugs, logged for after the Dec 17 reset

1. Two Stage-1 spellings of one compound refuse the whole run (`prefreeze_resolution.py:~864`; catecholamines). They should be merged as synonyms.
2. `validate_post_remap` (`stage_contracts.py:320`) still refuses id-less proteins, a gap in F22. ID_REJECT now produces such proteins, so abscisic acid failed. Until this is fixed, ID_REJECT should stay off for demos.
3. Runs started from a name alone pick papers that only mention the topic (creatine, GABA shunt and urea cycle, and the weak papers for histamine and taurine). Paper choice needs a relevance check.
4. The "no open-access full text" message gives no reason (serotonin/melatonin).
5. Caffeine: Stage 2 infers ADORA1/ADORA2A as inhibitors of the caffeine-to-paraxanthine step.
6. Spermidine/spermine:
   - a pyruvate-to-alanine step with SAMDC as its enzyme;
   - a duplicate "SAM to dcAdoMet + MTA" row;
   - spermidine-to-putrescine labelled APAO;
   - the SAM synthetase step missing.
7. Rhea completion hits its 30-record limit ("candidates_incomplete"), so the shikimate dehydrogenase step has no NADPH.
8. F19 expansion added no steps in any run (carried over from the earlier F19 finding).
9. The histamine and taurine runs are single steps with no enzyme.
