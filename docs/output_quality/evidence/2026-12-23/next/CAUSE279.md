# Job 279, part A: where the two faults enter

## H10, a placeholder as a name (s_aba, s_phaseic)
- Source: Plant Reactome records, cached. `R-ALL-1250412` (O2 [plastid], ChEBI:15379) lists `O2`, `phys-ent-participant85083`, `dioxygen`, ...
  `R-ALL-1130649` (ABA [cytosol], ChEBI:37569) lists `ABA`, `phys-ent-participant82641`, `(+)-abscisate`.
- The source holds real names. We pick the wrong one: `slim/t2pw_slim/lookup/reactome.py:118` (at 7b898ee5) takes the first name of 5 letters
  or more. `O2` and `ABA` are shorter, so the placeholder wins.
- Count: 251 cached records list a placeholder; 15 got one as their name; 0 have no other name. 217 pool rows: 2 names, 165 synonyms, 16 rows.

## H11, U+FFFD for a letter (p3 g_82, s_cysteine)
- The paper text is right: g_82 `papers/pmid-39117340.txt` and the cached PMC XML of PMC5912966 hold the Greek letters. No U+FFFD in either.
- The model's reply is broken: it holds control characters where the letters stood (g_82 `llm/PMID_39117340_1.json`; s_cysteine
  `.cache/llm/dfb584b9bb2ba653796d1acdd695d86ebfd73cf4.json`). The codes are not a mapping: one reply uses \u001b, \u007f; the other
  \u0011, \u001c, \u001b, \u007f, with one letter under two codes and one code for two letters.
- We write the sign: `slim/t2pw_slim/llm/schema.py:35` turns each control character into U+FFFD (on purpose, job 29b).
- So it is neither a broken source nor our wrong decoding. The brief's "no" condition (the source holds the sign) does not apply as written.
