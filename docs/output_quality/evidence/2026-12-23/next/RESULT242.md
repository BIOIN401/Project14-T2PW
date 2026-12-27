# Job 242: CO2 and hydrogencarbonate in the ruler

## Fault
C:/t/fast/j241/full/runs/r12, known step 6 (carbamoyl phosphate + ADP -> NH4 + ATP + CO2): missing, gap 1. out/fault.txt.
Cause: slim/tests/set/score.py, CURRENCY (line 30) and norm() hold CO2 but not HCO3-. run_steps drops ATP and NH3 from r17's inputs as currency and keeps HCO3- as the only key; the known side has CO2 keys. reverse_hits needs gout & rin, which is empty.

## Change
score.py +9 -4: one key for CO2, hydrogencarbonate, carbonate (norm), and the HCO3- names and ids are currency as CO2 is.
Beside the ruler: shape/check_forms.py (passes), shape/gap_baseline_j242.csv (99 rows, dev24_123 left out, the old csv kept).
Commits 496718f1 (code), 96ae178f (data). tests/unit 696 passed, 0 survivors. t2pw_slim 0.

## Counts
- 99 baseline rows: 1331 known, found 833 and present 899 before and after; no class, gap or path changes.
- 3641 distinct saved runs of those rows (on/out/*/*, fast/j2*/*/runs): one change, r12 FULL known 6, missing -> other direction, ours r17 (ATP + Ammonia + HCO3- -> ADP + carbamoyl phosphate + H2O + H+). Gap 1 -> 0. No other gap moves. (all.py skips runs whose file and gold name no CO2 or carbonate form.)
- So the pass mark "a rule that fits only r12: not merged" is met by the letter: on saved data it changes only r12.

## Not committed: variant B (one key, HCO3- not currency), 99 rows + r12 (out/varb.txt)
- r12 #6 missing -> other direction, ours r17.
- fresh24_205 #8 dashed -> found, ours r26 glutamine + HCO3- + ATP + H2O -> glutamate + carbamoyl phosphate + ADP + Pi; the known step uses NH3.
- fresh24_214 #10 other direction -> found, known CO2 + water -> carbamic acid, ours r13 cyanate + HCO3- + H+ -> carbamate + CO2.

## Other forms (scripts/fam.py, one key per family, no currency change)
ammonia, phosphate, diphosphate, sulfite, sulfide, nitrite, sulfate: 0 changes. selenide: 1 (fresh24_217 #7, "hydrogen selenide ion" against "hydrogenselenide"), left out.

## Also seen
The stored shape/gap_baseline.csv predates job 196: it differs from the HEAD ruler in 203 fields (e.g. dev24_113 gap 9 against 1). Old against new here is HEAD score.py against mine.

No ERRORS.md row: the brief gave no number. Scripts: j242/scripts (run.sh, show, near, near2, fam, dump, basecmp, diff, varb, all .py).
