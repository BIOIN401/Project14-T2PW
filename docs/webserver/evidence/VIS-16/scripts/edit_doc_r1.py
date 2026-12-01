"""Review round 1 edits to the VIS-16 record (work copy C:/t/vis16-work/VIS-16.r1.md). Each replacement must hit once."""
p = "C:/t/vis16-work/VIS-16.r1.md"
s = open(p, encoding="utf-8").read()
R = [
    ("ambiguous labels in the 260, and 6 right / 11 wrong outside them. The rule shipped: a reviewed list of the 46 wrong",
     "ambiguous labels in the 260, and 7 right / 10 wrong outside them (after review round 1, section 8). The rule\nshipped: a reviewed list of the 45 wrong"),
    ("and still writes F6P, MAG and single-shape G6P. A/B over the corpus and showcases: byte-identical (433 / 433 output\nfiles), so no PathWhiz A/B was needed.",
     "and still writes F6P, MAG and single-shape G6P. A/B over the corpus and showcases (round 1, section 8): the 388 corpus\nfiles (PWMLs, IRs) and every showcase output (pathway.pwml, ours.sbml, pwml_ir.json, final_payload.json) are\nbyte-identical; only the 9 showcase replay.json files differ, in their `src` line (the tree path). No PathWhiz A/B\nwas needed."),
    ("added the clear cases (R5P, Xyl, PQ,\n  DR1P, DolPP).", "added the clear cases (Xyl, PQ, DR1P,\n  DolPP; round 0 also listed `R5P`, a misread, section 8)."),
    ("| probe and skim rows outside them | 18 | 6 | 11 | 1 |", "| probe and skim rows outside them | 18 | 7 | 10 | 1 |"),
    ("| **(d) reviewed wrong list, any shape** | **92 / 0** |", "| **(d) reviewed wrong list, any shape** | **90 / 0** |"),
    ("| (b)+(d) | 92 / 12 |", "| (b)+(d) | 90 / 12 |"),
    ("| head (committed writer) | 92 / 0 |", "| head (committed writer) | 90 / 0 |"),
    ("(i) has 92 wrong cases (46 rows x 2 shapes).", "(i) has 90 wrong cases (45 rows x 2 shapes; round-1 numbers, `eval/eval_candidates_r1.txt`)."),
    ("- `refresh_short_names.WRONG_SHORT_NAME`: the 46 reviewed rows,", "- `refresh_short_names.WRONG_SHORT_NAME`: the 45 reviewed rows,"),
    ("plus `wrong_short_name` (46 ids)", "plus `wrong_short_name` (45 ids)"),
    ("New `tests/test_pwml_vis16_curated_short_names.py` (44 tests)", "New `tests/test_pwml_vis16_curated_short_names.py` (46 tests after round 1)"),
    ("Pyr, AKG, Man, GlcA kept\n  in both shapes;", "Pyr, AKG, Man, GlcA and\n  (round 1) `\u03b1R5P` 1987 kept in both shapes;"),
    ("`vis16-chain` hold. `scripts/bytecmp.py` -> `ab/ab_bytecmp.txt`: **433 files compared (corpus PWMLs and IRs,\nshowcase pathway.pwml / ours.sbml / pwml_ir.json / final_payload.json / replay.json), 433 identical, 0 differ.**",
     "`vis16-chain` hold. **Corrected in round 1 (section 8):** the round-0 `bytecmp.py` built each showcase head path\nwith a '/' string replace that never matched the Windows glob path, so its showcase half compared each file with\nitself; its \"433 / 433 identical\" holds for the 388 corpus files only. The fixed script (pathlib, relative paths)\non the round-0 replays (`ab/ab_bytecmp_r0_fixed.txt`): corpus 388 / 388 identical; showcases 45 files, 36\nidentical, 9 differ, all `replay.json`, each only in its `src` line (`C:/t/vis16-work/base/src` vs\n`C:/t/vis16/src`)."),
    ("1. **Keep a hand-reviewed list?** The fix is 46 reviewed PathBank ids,", "1. **Keep a hand-reviewed list?** The fix is 45 reviewed PathBank ids,"),
    ("4. **ACP tie (VIS-13 open question 8)**: unchanged by this task, still refused in the tie shape.",
     "4. **ACP tie (VIS-13 open question 8)**: unchanged by this task, still refused in the tie shape.\n"
     "5. **(review N1) \"Glu\" in a glucose text.** A text that writes \"Glu\" for glucose now gets a local id instead of\n"
     "   beta-D-glucose row 395. Accepted in review: the standard reading of Glu is glutamate (glucose is Glc), and 395 is\n"
     "   only one anomer. Options: (a) accept (current); (b) keep 395 when the record also holds a glucose name / synonym\n"
     "   (already true: a name or synonym agreeing with the row's full name keeps the id). Recommendation: (a).\n"
     "6. **(review N3) Fail-closed on a list file without `wrong_short_name`.** Every short-name-only match is then\n"
     "   refused (as for any malformed file since VIS-13), which also drops correct ids (Gln, S1P, ...) until the file is\n"
     "   fixed. Options: (a) keep fail-closed (current; consistent with VIS-13); (b) fall back to the in-code\n"
     "   `WRONG_SHORT_NAME` when only that key is missing (no correct id lost, ~3 lines). Recommendation: (a) unless\n"
     "   old-format files are expected in deployment."),
]
for a, b in R:
    assert s.count(a) == 1, a[:80]
    s = s.replace(a, b)
open(p, "w", encoding="utf-8", newline="\n").write(s)
print("ok", len(R))
