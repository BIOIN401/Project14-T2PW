# Morning report: demo14 (10 plant pathways) and the finished demo13 jobs, 2026-12-14

The test build (port 8811) ran these papers one at a time, by PMID only.

- **Code:** cb7e97ea on oq/integration, which includes fixes F20-F28.
- **Flags:** CONSOLIDATION, POSSIBLE_STEPS, NCBI_FULLTEXT, RHEA_EXPANSION, RHEA_ANCHORING and ID_REJECT, all on, as before.
- **Plants (demo14):** 8 of 10 passed.
- **demo13:** 3 of the 5 jobs that ran passed. The other 6 were withdrawn before starting, when the plan changed.
- **Drawings:** all 11 passes were drawn by the server, not the backup renderer. Each SBML has the same number of steps as the final data, and so does each drawing.
- **RAG:** it ran on 14 of the 15 jobs and added nothing to any of them (see below).

"Pass" only means the run finished and produced a drawing. **Sucrose and octadecanoic acid passed but are not good pathways.**

The files are in `demo14/` and `demo13/`: an svg, an html page and an sbml for each pass, and a .txt note for each failure.

## Plants (demo14, all run as Arabidopsis)

"Matched / missing / extra" counts PathBank steps, including synonyms and lumped steps. Where there is no usable template, the score is how many steps are right and backed.

| # | Pathway (PMID) | Result | Score | What is right and wrong | RAG | Time |
|---|---|---|---|---|---|---|
| 1 | Hexadecanoic acid (36762506) | pass | No template. **7 of 7 steps right**, plus 1 duplicate | Acetyl-CoA to free hexadecanoic acid, with the right enzymes (ACCase, MCAT, FAS, KAR, ENR, FATB). Backed by the paper; no Rhea matches. The duplicate acetyl-CoA to malonyl-CoA row has no enzyme | ran, nothing added | 68 min |
| 2 | Ascorbate (38300237) | pass | **0/6/13** against mouse SMP0063817. On biology: **all 8 plant steps right** | The 0 is expected: the mouse template is the animal route, and plants use a different one. The full plant route is there with an enzyme on every step, plus 5 recycling steps and 2 duplicates. Wrong: the import of L-galactono-1,4-lactone names L-GalDH, an enzyme, as the transporter | ran, nothing added | 34 min |
| 3 | Sucrose (38163636) | pass, **weak** | Template not available (see below). **1 of 2 steps right** | The sucrose-phosphate synthase (SPS) step is right. The last step also names SPS; it should be sucrose-phosphate phosphatase. Nothing upstream of fructose 6-phosphate and UDP-glucose | ran, nothing added | 18 min |
| 4 | Octadecanoic acid (32425958) | pass, **weak** | No template. **3 of 6 steps right** | **Octadecanoic acid itself is missing**: the chain stops at 18:0-ACP and goes on to 18:1-ACP. KASI, KASII and SSI2 are right. KASIII is shown making 18:0-ACP directly, and ACC is shown (twice) making malonyl-ACP instead of malonyl-CoA | ran, nothing added | 18 min |
| 5 | Arginine (26284079) | pass | Template not available. **9 of the 10 textbook steps right** | Glutamate to arginine, including both ways to ornithine and the carbamoyl phosphate step. The kinase step (NAGK) skips its product, N-acetylglutamate-5-phosphate. 5 further rows are duplicates or wrong, two of them with the wrong enzyme | ran, its additions were refused | 50 min |
| 6 | Proline (31872123) | pass | No template. **7 of 7 steps right**, plus 7 repeated or lumped rows | Both routes in (from glutamate and from ornithine) and the breakdown back to glutamate. The repeats make it look messy. GSA to P5C happens without an enzyme but is shown with P5CS1 | ran, nothing added | 13 min |
| 7 | Benzaldehyde (35292635) | **scope conflict** | - | The paper is about Petunia and the run asked for Arabidopsis, so the scope check refused it. The check did its job; Petunia is not in our organism list | ran before the refusal, nothing added | 14 min |
| 8 | Ethanol (30861072) | pass | **2/17/0** against yeast Ethanol Fermentation SMP0002356 (stand-in, see below) | Both ethanol steps are right (PDC1/PDC2 and ADH1), with by-products from Rhea. The 17 missing steps are glycolysis | ran, nothing added | 17 min |
| 9 | Serine (28615699) | pass | **3/5/0** against SMP0000829 | All 3 synthesis steps are right, with enzymes. The 5 missing steps break serine down or lie beyond it. Also shows which amino acids affect the first enzyme | ran, its additions were refused | 17 min |
| 10 | Threonine (19455135) | **fail** | - | The AI model answered with an empty `{}` on all 12 extraction calls. Catecholamines failed the same way in demo12b | did not run; the job failed first | 1 min |

## demo13 jobs that finished

| # | Pathway (PMID) | Result | Score | What is right and wrong | RAG | Time |
|---|---|---|---|---|---|---|
| 1 | Steroidogenesis (human, 35263051) | **scope conflict** | - | Our bug: the scope check read "Steroidogenesis in Homo sapiens" as a different pathway from "Steroidogenesis" | ran before the refusal, nothing added | 5 min |
| 2 | Heme (human, 32121449) | pass | **8/13/1** against SMP0000024 | **All 8 synthesis steps**, each with its enzyme and by-products from Rhea, plus 10 transports. The 13 missing steps are side products and heme breakdown. The extra is heme to iron by heme oxygenase, which leaves out biliverdin | ran, 4 candidates accepted, none usable | 51 min |
| 3 | Ketone bodies (human, 27983603) | pass | **6/0/0** against SMP0000071 | Every PathBank step, plus 3 reversed or repeated rows. Wrong: the acetoacetate + succinyl-CoA step names BDH; it should be OXCT1. HMG-CoA appears under two names | ran, nothing added | 18 min |
| 4 | NAD (yeast, 32092906) | pass | **14/2/2** against SMP0002338 | Missing: the SIR2 and nicotinic acid riboside steps. Wrong: Bna2 is added to five steps that belong to other enzymes, and two steps show pyrophosphate where PRPP is needed. Some repeated rows | ran, its additions were refused | 41 min |
| 5 | Jasmonic acid (Arabidopsis, 34746762) | **error, timed out** | - | Stopped at the 88-minute limit. 52 minutes went by in one gap before the audit answer, and two AI calls ran to their maximum length (about 7 minutes each) | ran, nothing added | 88 min |

Withdrawn, never started: carotenoid, bile acid, pantothenate/CoA, glutathione, histidine, and the catecholamine rerun.

## RAG

`RAG_ENABLED=true` took effect. LM Studio's embedding model is answering, and the AI calls that read the retrieved passages are in 14 of the 15 job traces. No log shows more than one round.

No round changed a pathway:

- **Nearly every candidate step was rejected**, mostly because the quoted sentence did not clearly say what turns into what.
- **Four rounds were thrown out as a whole.** The check on changes refused them for NAD, arginine and serine; for hexadecanoic acid the round stopped at the mapping stage.
- **Most passages came from the job's own paper.** A second paper shows up for heme, ascorbate and proline.

The logs say "no evidence retrieved, check that the embeddings endpoint is running". That message is misleading: evidence was retrieved and then rejected.

## Templates

Three of the templates you listed are not in our local PathBank copy, and pathbank.org blocks scripted downloads: tomato sucrose SMP0000861, arginine SMP0729719 and yeast ethanol SMP0124833. Sucrose and arginine are therefore scored on biology. Ethanol is scored against another yeast pathway, so its count may change with the right template.

## Best to show the professor

1. **Heme.** All 8 synthesis steps, each with its enzyme, by-products from Rhea, and the transports between compartments. It is a large drawing.
2. **Ascorbate.** The complete plant route from fructose 6-phosphate, which the mouse template does not have.
3. **Hexadecanoic acid.** Short, complete and correct.
4. **Serine** or **ethanol** as small, clean examples.

Avoid sucrose and octadecanoic acid. Arginine and proline are right at the core but cluttered by repeated rows.

I scored the steps from the data and the SBML. I did not look at the delivered drawings as images, so **open each one before showing it**.

## New bugs, logged for after the Dec 17 reset

1. Empty `{}` answers from the AI model fail the whole run, and the retries get the same answer (threonine, and catecholamines earlier).
2. The scope check refuses a pathway name that only adds the organism (steroidogenesis).
3. Long waits before the audit answer: 52 minutes for jasmonic acid, 28 for hexadecanoic acid, 22 for arginine. Cause not yet known.
4. A run can pass without its target molecule in the drawing (octadecanoic acid).
5. Wrong enzyme on a step: sucrose (SPS for the phosphatase), ketone bodies (BDH for OXCT1), NAD (Bna2 on five steps), arginine (two rows).
6. The same step is drawn more than once, full and lumped (proline, arginine, NAD, ketone bodies).
7. An enzyme is accepted as a transporter (ascorbate, L-GalDH).
8. RAG adds nothing, and its log message blames the embeddings server.
