VERDICT: APPROVE
Reviewed: oq/F2-source-count 5676497c..302b2692, round 6 (one commit by the implementer: source_count.py, paper_names.py, 5 tests, docs).

No count on a saved run is wrong in the good direction, and 44 of 205 and 37 of 189 are right. But the answer to the main question is YES: `paper_abbreviations` ties wrong names, on real papers too (11 of 56 pairs).
None of them changes an F2 count, so they do not block F2. F7 picks sentences by these names: fix S1 and S2 before F7 calls the module (its branch holds the file but does not call it yet).

  [should-fix, S1, before F7 uses it] paper_names.py `paper_abbreviations`: the recorded name may be only the TAIL of the paper's longer name, and nothing checks that the abbreviation fits the name.
  Wrong for molecules, both in the urea_cycle study paper:
    GMP  -> cyclic GMP   from "cyclic GMP (cGMP)" read as "ABBR (name)": GMP is another molecule.
    LOLA -> aspartate    from "L-ornithine-L-aspartate (LOLA)": the salt is not aspartate.
  Wrong for proteins and genes (never a main participant, so no effect on the counter): L234F -> HSD17B12 (a mutation), P26L and p26l -> AaDHAADH (a mutant), M623 -> NIT-7B (a residue), G552 -> NIT-7A and
  G558 -> NIT-7B (strains), HS -> HvACT-2HS1 (cut out of "2HS"), INSENSITIVE-4 -> ABI4 (cut out of "ABSCISIC ACID INSENSITIVE-4"), TPB -> TPB genes (the paper uses TPB for the pathway).
  Hand-made sentences show the same for DMAPP -> pyrophosphate, KAPA -> aminopelargonic acid, iNOS -> NOS, and "(HPLC)" or "(Fig2)" after a name.
  Fix: refuse when a hyphen or a word of a longer name stands directly before the recorded name (or before the abbreviation in the second form); ask that the letters of the abbreviation occur in order in the name.

  [should-fix, S2, before F7 uses it] two meanings: refused only when the other meaning is written "words (AB)" and the initials of the words fit ("amino acid (AA)", "arachidonic acid (AA)").
  NOT refused (hand-made): "N-acetylglucosamine (NAG)", "dehydroascorbic acid (DHAA)", "AA (arachidonic acid)", "AA, arachidonic acid". On the 27 papers no accepted molecule abbreviation has a second meaning.
  Fix: any other "X (AB)" or "AB (X)" in the paper whose X is words, not a recorded name, refuses AB. Figures, doses and citations after "AB (" are common (MEM, PSA, DHAA), so X needs the letter test of S1.

  [should-fix] source_count.py `_mentions`: names are compared in lower case, so NO (nitric oxide) is found in the word "no". In the urea_cycle paper 7 real sentences pass for the iNOS / eNOS steps only in this way.
  No saved step rests on one. Compare names of 3 characters or less with their case.

  [should-fix] the reason "quote names only the enzyme" is untrue for part of the steps it is written on, and these count as unsourced although the quote names both ends (error in the safe direction). The saved
  nine have no raw text (token index only), so no abbreviation is read: "GSA is converted to ALA by GSA aminotransferase", "HMB is converted into ... uroporphyrinogen (Urogen) III", "extracellular DHNA accumulation".
  With the paper's text given, chlorophyll goes from 7 such steps to 4; CHLP, CAO, UROD and CPO stay ("Chl a", "protoporphyrinogen (Protogen) IX"). Say "the quote names no main participant by a recorded name",
  and say in the RESULT that the +7 of chlorophyll is mostly this. Not in the RESULT either: r4-four 25 -> 49 and oq50-head9j 88 -> 130 (lipid-a +17, mostly right: "removal of UMP by LpxH").

  [nit] `ENZYME_AFTER` takes ordinary words for enzymes ("5-HT release", "citrulline increase") and misses "DAPA-aminotransferase" and "biotin protein ligase" when a word stands between. No saved quote is hit.
  [nit] KAPA, DTB, DHNA, FPP, HA, LPS and others are refused because the abbreviation also fits a second row. Safe, but names are lost.

Pairs read from 27 saved papers (each checked by hand; 56 pairs, 45 right, 11 wrong as above). Right:
  PMC12059215 DHT, E1 estrone, E2 estradiol | PMC12180156 SHMT | PMC12312563 ThDP | PMC12369002 C4-reductase = HS41.18 | PMC12421875 DHNA, DMK | PMC12444477 HflB = FtsH, LapC = YejM, YciM = LapB
  PMC12505894 FPP | PMC13170813 FA feruloylagmatine, HB hordatine B | PMC13231680 MEM, PSA | PMC13486683 SA | PMC13534948 Q2S9J9 = HapC (accession) | PMC13399965 IFNLR1, IL10RB
  PMC5130987 ALA, DV-Chlide, DV-Pchlide, GSA, HMB, PBG | PMC7232280 GTP, MPT, MPT-AMP, cPMP | biotin DAPA | irinotecan CPT-11 | urea_cycle NAG, NO, cGMP, sGC
  artemisinin AA, AD, AO, AOH, ART, DHAA, DHAO, FPS, IPP. No pair: PMC10031235, 12096016, 12452463, 12782028, 12856317, 12983300, 13278307, 13364408, 7059786 (some have refusals only).

Judged and sound:
  - 37 -> 44 of 205 (TR1-kit, TR2-kit, oq-wA2) and 32 -> 37 of 189 (consolidation on): element by element only the predicted steps change, each rests on an enzyme-only quote, no element gains a source.
  - The one study step that rests only on abbreviations, "AOH can further be oxidized to AO", is right: AOH = artemisinol, AO = artemisinic aldehyde. In real urea_cycle sentences GMP and LOLA never decide anything.
  - Other sets: oq50-head13 28 -> 38, oq76-a2 5 -> 6. No step in any set is sourced through a wrong abbreviation.
  - `drawn_name` tries the whole name first; baseline regenerated. Merge with oq/train-1 clean, fatal lint clean, diff inside the boundary.

How checked: C:/t/vis-runs/scratch/oq/F2/rv6/ (scan.py and second.py the pairs, cmp.py old against new, raw9.py with raw text, inj.py real sentences, toy.py hand-made), the count runs through bounded_run, 0 survivors.
Tests: I read the logs F2-r6 and F2-r6b (red 4 failed / 1 passed, green 78 passed, 0 survivors) and did not repeat them. Not checked: F7's own code; enterobactin with its raw text (the saved text is another paper).
