# Job 271, reader b (biochemist)

All judgements here are AI-made. No person has checked them.
Step ids are from `see/tNN/pathway.json`. Workings: `ref.txt`, `cnt.txt`, `p_see.txt`, `p_p3.txt`, `ref/` in this folder.

## One line for each pathway: what a reader would most want changed

| row | worst thing | record it was judged by |
|---|---|---|
| t01 galactose degradation, Arabidopsis | The main route starts at galactose 1-phosphate and runs through R2 (R00955). UniProt says the protein shown there does not have that activity. Galactokinase, the true first step, is only dashed (R1, R8) | UniProt Q9FK51, Q9SEE5, Q9C5I1 |
| t02 glutathione, human | Solid trypanothione and tryparedoxin steps (R39 = R08363, R40 = R08364). UniProt has no human entry for the enzyme that makes trypanothione (EC 6.3.1.9) | UniProt search. Reactome 174403 gave one event only, so the main route was NOT judged |
| t03 phylloquinol, Arabidopsis | Reads well. Early enzymes carry bacterial names (menF, menD, menE, menB); UniProt names the plant proteins ICS1, PHYLLO, AAE14 and MENB | UniProt Q9S7H8, Q15KI9, Q8VYJ1, Q8GYN9 |
| t04 cysteine, human | The two main steps are told twice: R2 = R75 (R01290 / RHEA:10112) and R1 = R76 (R01001 / RHEA:14005), as "cystathionine" and "L,L-cystathionine" | UniProt P35520, P32929; Rhea |
| t05 carotenoids, Arabidopsis | A second, all-trans route from phytoene to lycopene is told as confirmed (R9, R10, R11, R77). UniProt gives the plant enzymes the cis route only. Two steps are also told twice (R15/R79, R29/R80) | UniProt Q07356 and the ZDS1, CRTISO entries; Rhea |
| t06 cholesterol, human | The start of the route runs backwards: R11 then R10 go from lathosterol to zymosterol. Lanosterol and all before it is missing | Reactome R-HSA-6807052, R-HSA-6807064, R-HSA-195690 |
| t07 glycerol, E. coli | R7 is R5 once more without its glycerol 3-phosphate (both R00849 / RHEA:18977). R8 has the wrong enzyme number and direction for E. coli | UniProt P0A6S7; Rhea |
| t08 LPS III, E. coli | The title promises lipopolysaccharide. The route stops at KDO2-lipid A: the core sugar steps are missing | UniProt pathway lines |
| t09 very long chain fatty acid oxidation, human | Uptake (R1) and activation (R2) are told after the oxidation they come before. The class "VLCFA-CoA" does not join "C26:0 CoA" | Reactome 390393 and 9914143, with preceding events. The pathway's own list gave one event |
| t10 5-aminolevulinic acid, Arabidopsis | The text says no molecule has the product's name. The file holds it as "ALA", with that synonym. The route then runs on to heme | UniProt pathway lines |
| t11 melibiose, Arabidopsis | The route passes the title molecule and ends in sucrose | General enzyme entries only (EC 3.2.1.26, 2.4.1.82). No page on melibiose biosynthesis was read, so the route itself was NOT judged |
| t12 allantoin, Arabidopsis | R23 is written with oxygen giving hydrogen peroxide (EC 1.17.3.2). UniProt has the plant enzyme with NAD+ (EC 1.17.1.4). The text also says no confirmed step makes allantoin, beside a route that ends in S-allantoin | UniProt Q8GUQ8, O04420, Q9LVM5, Q94AP0 |

## Idea 1. One reaction told once, also when one copy cites KEGG and the other Rhea

1. **Fault.** Solid pairs: t04 R1/R76 and R2/R75; t05 R15/R79 and R29/R80; t07 R5/R7. Dashed copies as well: t04 R1/R22, t10 R5/R18.
   In the t04 overview the same two arrows are drawn in two rows, under two names for one molecule.
2. **Change.** `build/rejoin.py`, `_again` (364 lines now): about 15 to 20 lines, plus a small lookup of Rhea's own cross-references.
   Read each cited record as one reaction, whichever database it came from. Join two steps when all their records are one and the same
   reaction, they share a main molecule on each side, they run the same way, and their places do not disagree. Keep the fuller step.
   Today KEGG is compared with KEGG and Rhea with Rhea only.
   The t05 pairs need one more thing: plastid against its own inner part must count as agreeing. That is part of the rule to test.
3. **Reach.** 3 of 12 plainly (t04, t05, t07). My trial rule found 6 solid pairs in the 12: 5 right and 1 doubtful
   (t01 R7/R53, two forms of galactose under one record). It could break: steps that truly happen in two organelles
   (older plant rows g_15 r7/r8, g_70 r1/r5, g_43 r20/r66), a pair in opposite directions (g_76 r13/r30), and a sugar's two forms.
4. **Test, free.** Run the full rule, with the guards, over the saved finished files and label every joined pair.
   My trial did not have the place and direction guards, so its plant pairs are not a score.
   "No" if any joined pair is two different reactions, or if fewer than 3 of these 12 change.
5. **Closest.** RANK250 idea 7 (b2, not closed) named this for 2 or 3 rows and did not measure it across the two databases.
   A170 and A183 and jobs 187, 219, 228 join within one database. NOW row 86 says not to work on repeats again to mend route breaks.
   The reason here is different: the reader sees one step twice. No break is claimed to close.

## Idea 2. The text knows the title molecule by all its names

1. **Fault.** t10: "no molecule in the file has the name of its product" is false, R2 and R5 make it.
   t12: "no confirmed step makes" the product, beside a route that ends in its (S) form.
   t10 and t11: the route told runs past the title molecule.
2. **Change.** `out/describe.py` (387 lines, so the helper goes in `describe_terms.py` or `route.py`): about 10 lines.
   Match the title to a molecule by name and synonyms, as `checks/off_route._goal` already does, then by a name that differs only in a
   leading stereo mark. Accept only a single match. When the title says biosynthesis and no route was stored, stop the fallback route
   at that molecule. Text only: no step, line or SBML changes.
3. **Reach.** 3 of 12 (t10, t11, t12). In 100 older plant rows the false sentence stands in 8, though a solid step makes the molecule:
   7 by synonym (g_20, g_39, g_43, g_44, g_50, g_58, g_62), 1 by stereo mark (g_77).
   Limit: t10 and t11 are older runs with no stored route. A run today asks the model for one, so the route half may help fewer new runs.
   Without it the count is 2 of 12 (t10, t12). It could break: a short synonym shared by two molecules, hence the single match.
   A stereo form that differs must be named as what it is. t08's sentence is true and must stay.
4. **Test, free.** Write the text again for the 12 and the 100 saved rows and read each changed sentence.
   "No" if any changed sentence names a wrong molecule, if t08 changes, or if fewer than 6 of the 8 plant rows are put right.
5. **Closest.** NOW row 76 (few rows pass through the title molecule), A209, A180, A97 (shared short names).
   New: those counts read the main name only, so some of the "none" rows do hold the molecule, and the sentence printed is false.

## Idea 3. Say on the step when its enzyme number is not recorded in the organism

1. **Fault.** t07 R8 (EC 1.1.1.8), t10 R5 (EC 2.3.1.37), t12 R23 (EC 1.17.3.2). Each is solid. UniProt has no entry with
   that number in that organism, and the step cites no KEGG gene of it.
2. **Change.** A sentence on the step and in the description, about 15 to 20 lines: a lookup in `checks/`, the sentence in
   `out/describe_terms.py`. The step stays solid and stays in the SBML. Both files' sizes must be checked first.
3. **Reach.** 3 of 12, one step each, out of 180 solid steps (21 of them have no full number and are skipped).
   In all 3 the reference disagrees with the step as written. This is a small sign, less visible than ideas 1 and 2.
   It could break trust in right steps: UniProt does not give every protein a number. It does NOT catch t01 R2, where KEGG lists a gene.
4. **Test, free apart from UniProt lookups.** List the hits in the saved plant rows and label 30 against UniProt and Rhea.
   I have not labelled them. "No" if more than one in four is right as written, or if fewer than 1 row in 10 has a hit.
5. **Closest.** A89 (e) (dashing such steps lost right ones), A36, NOW row 74 / A212.
   New: nothing is dashed or dropped, it is only said. It does not ask why a gene is missing (stopped job 154).

## Not brought as ideas

- Broken letters: the t04 enzyme names show a replacement sign where a Greek letter stood. 1 of 12, already open as H11.
- Side pieces from molecules the organism does not make (t02, t05): NOW row 88 tested four rules and closed it.
- The backwards start of t06: turning rules are closed (A132, A195, NOW row 77).
- Places and missing steps: closed or stopped.

## Limits

- Not judged: the t02 main route and the t11 route, for want of a page that could be read.
- I looked at the pictures of t02, t04, t05, t07, t09, t10 and t12. For t01, t03, t06, t08 and t11 I read the text and the file only.
- Nothing was built, so no unit tests were run. The counts come from trial scripts in this folder.
- The run wrapper wrote its reports to `C:/t/slimfetch/j271/wrap/b-*.json`, outside this folder: it takes no job name with a slash.
