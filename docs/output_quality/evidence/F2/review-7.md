VERDICT: APPROVE
Reviewed: oq/F2-source-count 0df7fa9e..a726320f, round 7 (paper_names.py, source_count.py, 6 new tests, docs).

Round 7 changes no verdict on any saved count: 12 counts, round 5, 6 and 7 code run on the same files, element by element. The 11 wrong pairs are gone. But the reader is not closed for F7: see S1 and S2.

ANSWER TO THE COUNT QUESTION (25 -> 49, 88 -> 130)
Not round 7, not another kit, not another way of counting. 25 and 88 are the ROUND 5 code; the jump is the ruled ROUND 6 rule "a step quote must name a main participant". Review 6 listed the same jump.
  set           elements  round 5  round 6  round 7
  r4-four            237       25       49       49
  oq50-head9j        448       88      130      130
  TR1-kit            205       37       44       44     oqkit-oq41-r4on 189: 32, 37, 37     oq50-head13 218: 28, 38, 38     oq76-a2 38: 5, 6, 6
  r7-chlorophyll     108       20       27       27     with its paper text 21, 25, 25      r7-lipid-a 91 with its text 15, 32, 32     r7-menaquinone 38 with its text 10, 11, 11
  r7-sour-taste 21: 11, 13, 13     r7-irinotecan_live 25: 1, 4, 4
The steps that moved (round 5 -> 6), each quote read:
  r4-four, 24 steps. 22 right: urea_cycle CPS1, OTC, ASS1, ASL; irinotecan_live 3 enterohepatic transports (the quote says only "drug"); lipid-a 15 (enzyme names, paper titles, "removal of UMP by LpxH").
    2 WRONG, the quote does describe the step: lipid-a `UDP-3-O-[(R)-3-hydroxymyristoyl]-a-D-glucosamine N-acyltransferase reaction` ("... as a precursor of UDP-N2,O3-bis [(R)-...": both ends named, a space
    and a "3-0" typo hide them) and `LpxL reaction` ("sequentially acylated by LpxL and LpxM to finally form Kdo-lipid A"; the product row is called "Kdo-lipid A (LpxL product)").
  oq50-head9j, 42 steps. 28 right: the same 15 of lipid-a, coenzyme-a 7, ceramide synthase, CHLP, EntA, MenF, sour-taste 2.
    4 open: furochromone SdPCS, SdPC, SdOMT twice name the molecules only by the paper's compound numbers ("converted 4 and 7 into 5 and 8"). True quotes, but no code can check them.
    10 WRONG: the same 2 of lipid-a; chlorophyll GSAT, DV-Chlide to MV-Chlide a, CAO, UROS, UROD, CPO; ent-item6 EntE ("2,3-DHB is adenylated by EntE"); menaquinone DHNA export ("extracellular DHNA accumulation").
    Cause: these saved runs carry no raw paper text, so the paper's abbreviations cannot be read. With the text, GSAT, DV-Chlide, UROS and DHNA export are sourced again; CAO, UROD and CPO stay
    ("Chl a", "protoporphyrinogen (Protogen) IX").
  All errors are in the safe direction (a true quote shown as missing), were named as the cost of the rule in review 5, and the new reason now says the truth about them. So they do not block.

PAIRS (my own list, 27 papers)
  56 pairs in round 6, 50 now. All 11 wrong ones are gone; 38 of 45 right ones stay; the 7 lost are the ones the worker names. 12 are new: 11 right (2,3-dhb, 2,3-didhb, ACC, myr-UDP-GlcN, myr-UDP-GlcNAc,
  FeEnt, FP, FPP, L-Ara4N, DMS, GUS), 1 WRONG: DHB -> 2,3-dihydro-2,3-dihydroxybenzoate (PMC12452463). So "0 wrong" in the RESULT is not right.
  Steps of the 27 papers (137 verified quotes): 2 gained, both right (EntE via 2,3-dhb, FP to farnesol); 1 lost: PMC7232280 "NIT-9E domain accepts the synthesized MPT-AMP ..." is now unsourced, because MPT-AMP is lost.

  [should-fix, S1, before F7 uses it] paper_names.py `paper_abbreviations`: only a hyphen before the recorded name is refused, not a WORD of a longer name. When both begin with the same letter the wrong tie stays:
    "phosphoribosyl pyrophosphate (PRPP)" -> pyrophosphate, "presqualene pyrophosphate (PSPP)" -> pyrophosphate, "methyl malonate (MMA)" -> malonate (hand-made sentences, real abbreviations).
    Fix: if the words before the name together with the name also fit the abbreviation, and fit it with fewer letters missing or use a letter the name cannot, refuse.
  [should-fix, S2, before F7 uses it] second meanings that still pass:
    a) `_same_meaning` takes a name that contains the other as the same molecule. That is the DHB case: the paper writes both "2,3-dihydroxybenzoate (DHB)" and "2,3-Dihydro-2,3-Dihydroxybenzoate (DHB)".
    b) `ab.casefold() not in x.casefold()` (meant for "MPT-AMP") drops every meaning that contains the letters: "phosphatidic acid (PA) ... palmitic acid (PA)" is accepted. Test whole words, not letters.
    c) a one-word meaning is never seen: "glutamate (GLU) ... glucose (GLU)".
  [should-fix, S3, before F7 uses it] the bracket of a row's own name is taken without `fits` and without looking in the paper: "Fe (III)" gives III, "Zn (II)" gives II (both exist in saved payloads), "Ca2+ (ER)" would give ER.
    Then "class III" names iron. No saved step passes through one.
  [should-fix] RESULT, round 7: "25 (review 6)" and "88 (review 6)" must read "round 5 code"; add that round 6 already gave 49 and 130; correct "0 wrong".
  [nit] short names are compared without the old folding: "H + enters" no longer names H+, "KDO" no longer names Kdo. No saved step loses its source; FLU (chlorophyll) loses one quote about the mutant and keeps its id.

Judged and sound: NO is no longer found in "no". "quote names only the enzyme" now appears only where a main name starts an enzyme name (DAPA aminotransferase), all other cases say "quote names no known participant"; both
are counted. `AOH can further be oxidized to AO` stays sourced through AOH. Fatal lint clean, merge with oq/train-1 clean, diff inside the boundary.

How checked: C:/t/vis-runs/scratch/oq/F2/rv7/ (cmp.py three codes, scan.py pairs, steps.py steps, own.py 816 payloads, toy.py hand-made); cmp.py through bounded_run, 0 survivors.
Tests: I read F2-r7.log (84 passed) and F2-r7-green.json (exit code 0, 0 survivors, after the last code edit); I did not rerun them. The queued job F2-r7-old had not run; my own run of the old code replaces it.
