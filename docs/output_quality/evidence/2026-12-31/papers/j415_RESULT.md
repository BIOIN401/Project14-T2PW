# Job 415 result: json_schema for the extract reply. Marks FAIL (precision, no loss); shape passes
Branch slim/fetch-j415, commit 3783d9d0 (frozen tree C:/t/frz-3783). Old tree C:/t/frz-e3dc. Not pushed, not merged. ERRORS.md row: not written, the brief gave no number.

## Build
t2pw_slim: +48 -7 (client.py 10/5, extract.py 3/2, schema.py 35/0). EXTRACT_SCHEMA in schema.py, strict, every object closed and fully required; steps are anyOf reaction (inputs and outputs minItems 1) or transport (may be empty). ask_json(schema=) sends response_format json_schema; on HTTP 400 with a schema, that call goes on as json_object and the text is kept in llm.schema_refused. Cache key gets "+schema" so old json_object replies are not reused. tests/sample.py FakeLLM got `schema=None`; new tests/unit/test_extract_schema.py (2 tests). Unit suite: 807 passed (the 2 new included), 0 surviving processes.
Provider took json_schema: yes, 0 refusals in 48 runs (refused 0 in every DONE line), 0 failed calls.

## Marks (24 papers, 2 runs a side, each run its own model cache; scripts bench2.py, bench2.sh, sum.py, viol.py, lost.py)
| run | said | paper-steps | solid | solid/paper | all-solid | cost $ |
|---|---|---|---|---|---|---|
| old o1 | 197 | 175 | 52 | 0.297 | 139 | 0.0810 |
| old o2 | 209 | 185 | 58 | 0.314 | 145 | 0.1246 |
| new n1 | 209 | 182 | 54 | 0.297 | 145 | 0.0923 |
| new n2 | 213 | 173 | 53 | 0.306 | 142 | 0.0805 |
Means: old solid 55.0, precision 0.3055 (110/360), cost 0.1028; new solid 53.5, precision 0.3015 (107/355), cost 0.0864.
- Precision: new 0.3015 vs old 0.3055. FAIL (by 0.004, inside the old runs' own spread 0.297 to 0.314).
- No loss: 53.5 vs 55.0 solid. FAIL (inside the old spread 52 to 58).
- Shape: "one side empty" old 4 and 5, new 0 and 0. PASS. Replies failing to parse: 0 in all four (no "not an object"). PASS.
- Cost: 0.84 times old. PASS.
Verdict by the pass table: fail on two marks, both by amounts smaller than the run-to-run spread; the pass mark was fixed before.

## viol.py counts (steps; two or more outputs; chain words; input not in quote; output not in quote; quote not in text; participant not in text; one side empty)
- o1: 229; 56; 39; 33; 28; 22; 8; 4
- o2: 246; 55; 38; 44; 30; 24; 12; 5 (plus 1 no quote)
- n1: 245; 59; 42; 44; 38; 31; 16; 0
- n2: 245; 57; 34; 39; 33; 34; 17; 0
The schema removes the empty side but "quote not in text" (22,24 to 31,34) and "participant not in text" (8,12 to 16,17) rose in both new runs. A cause is not tested; one reading is that a step that would have been left out (empty side) is now filled with an invented name.

## Solid steps lost in both new runs and found in both old (lost.py, matched on normalised compound names)
4 listed, 3 of them name variants of steps the new runs also have (A1 glutamate + N-acetylglutamate semialdehyde to alpha-ketoglutarate + N2-acetylornithine; A1 glutamate dehydrogenase; B7 glutamine + 2-oxoglutarate to glutamate: new side writes "ketoglutarate" or drops H). The one real loss: A1 N2-acetylornithine + H2O to acetate + ornithine (a real arginine biosynthesis step, so right, not recovered in either new run). Gained in both new, in neither old: the 3 name-variant twins above. Net real: -1 right step on A1 in 2 runs, inside noise.

## Not done
Connectivity and gap measure need whole runs; marks above do not all pass, so stopped. Money: bench cost about $0.35 in all, under the $0.60 stop.
