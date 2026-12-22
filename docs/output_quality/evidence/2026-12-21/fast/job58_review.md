**Job 58 (ec368b46 on eba30c46): APPROVE WITH CONDITIONS**

Measured: `tests/unit` 351 passed, 0 survivors (`--basetemp=C:/t/j58rev/ut`). Files are 318 lines or fewer, ruff finds nothing new. Live fast set (C:/t/fast/j58/vs_base.txt), 8 scored rows: found 91 to 115, extras 99 to 98. Without p_9: found 91 to 87, extras 99 to 86. Hold totals: 49/135 found, 79 extras, 5/10 passing. ce01 had 47/135, 95, 4/10. basehold/ was not written (runA.out is still running), so ce01 is the only comparison.

1. **Folate -5, glycolysis -2: the cause is the title test, nothing else.** s_folate's map is map00670 "One carbon pool by folate", but the run is named "Folate metabolism". So all 26 gene-backed steps go possible. Every lost step has an hsa gene by EC in its own note: R00941 (10840), R02302 and R03189 (10841), R02235 (1719). The EC-only gene check and KO-only genes play no part. The 5th lost step (fMet-tRNA) was a scorer chain match. p_1 loses aldolase R01068 and R09532 because "Glycolysis" is not "Glycolysis / Gluconeogenesis". No general change inside the rule keeps these without the plant neighbours:
   - "the title contains the target" is the frame's own map choice (kegg.py:139). Every frame map would count as the pathway's own, and serine, sucrose and ascorbate would take whole neighbour maps.
   - "the name's words are a subset of the title's words" would save glycolysis. But it makes "Tryptophan biosynthesis" own the Phe/Tyr/Trp map and "Proline metabolism" own map00330.
   Acceptable? Overall it finds more and adds no more wrong steps (found +24, extras -1). That meets "a fix that adds more wrong steps than it finds is not a win". It is still a regression on two scored rows: those steps are dashed, not dropped, but they leave the SBML. **Condition A: the product owner accepts this trade in writing.**
2. **General, and how it fails on wording.** `own_map` compares `pw.name` with KEGG's title after case and punctuation only (kegg_solid.py:24-30). No name or id is added. "Citric acid cycle" vs "Citrate cycle (TCA cycle)", "Folate metabolism" or "Glycolysis" all fail. So the result depends on the user typing KEGG's exact title: "BCAA degradation" would leave all 28 p_9 gains dashed. The failure is the safe one (possible, never a wrong solid step). The regex handles titles that contain brackets.
3. **Arginine (g_5): of the 6 new solid steps, every one the rule made is wrong, and the rule made none that are right.** Measured against plant01 row 5, which has 10 reference steps, all already solid:
   - Wrong, all on map00220 itself: R00253 GS, R00256 glutaminase, R00258 ALT.
   - Wrong direction: R02283 written in KEGG's order (N-acetylornithine + 2-OG -> NAGSA + Glu), the reverse of stated r64. The frame's `reverse_of` runs before the search loop adds r64, so nothing demotes it.
   - Urease R13420: was stated, now filled.
   - Not this job: R00239, R00245 and R00667 (proline, ath00330) and NAGS r71 came from the search loop.
   Even an exact-title map is wider than the pathway.
4. **Orphans and reachability.**
   - `kegg_parse.is_class` is now dead: its only uses are the `noqa` re-export at kegg.py:29 and test_j29.py:12-15.
   - Stale text: kegg_promote.py:4 and :13 still mention `kegg_map.grow`; orient.py:116 says "a step orient promotes below".
   - Bridge, spontaneous and one-sided still run, but they can only fire on own-map steps that the frame left possible: a KO gene but no EC gene, or no EC at all. They fired 0 times in all 34 live runs.
   - Spontaneous breaks the stated rule: it makes a step solid with no gene.
   - kegg_onesided.py (+3/-3) is outside the declared file boundary. The change is mechanical (it follows the new bool return of `make_solid`).
5. **Records.** kegg_solid.py:5 says "about two in three", but A41's own table gives 214 right to 176 wrong (55%). A41 reports replay numbers only.

**Small:** t2pw_slim/ +58/-168 (kegg_map -51, kegg 8/45, kegg_link 8/29, orient 4/24, kegg_solid 26/6, kegg_promote 9/10, kegg_onesided 3/3). tests/ +16/-59. ERRORS.md +1. Net deletion: good. It could be clearly smaller: the frame already fills every own-map step with an EC gene, so bridge, one-sided and spontaneous (kegg_onesided.py 65 lines, most of kegg_promote.py, kegg_free.py 41 lines) can go. One option: put the KO test (`gene_test`) into the frame's `ok`, then delete them.
**General:** no added pathway, compound, reaction, EC, gene or PMID. Already in the code before this job: R00220, R02287.

**Conditions:**
- A. The product owner accepts folate -5 and glycolysis -2, with the reason (title mismatch, and no general fix inside the rule).
- B. Delete `is_class`, its re-export and its test. Fix the stale lines at kegg_promote.py:4,13 and orient.py:116.
- C. Correct kegg_solid.py:5 and add the live fast and hold numbers to A41.

**Follow-ups:**
- (i) In kegg_hold, which runs last: a filled weak_direction step that a stated step runs the other way goes possible (g_5 R02283).
- (ii) Delete bridge, one-sided and spontaneous, or fold the KO test into the frame's `ok`.
