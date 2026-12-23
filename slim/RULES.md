# Slim T2PW rules

These are the standing rules. They come word for word from the plan "T2PW slim rebuild plan"
and from Angad. Read this page before changing any code under `slim/`.

## The eight standing rules

1. A missing id is a note, never a reason to drop anything.
2. Obvious elements can just be right. Water in a hydrolysis needs no source beyond `common_sense`.
3. Rhea is a backup source for reactions. It fills gaps. It never overrides the paper.
4. Flesh out every step the paper states. Merge only true duplicates.
5. Steps the paper calls unclear or proposed are `possible`: drawn dashed, left out of SBML. So is a step that no database
   confirms (no database record and no Rhea match), whatever the papers say (product owner, 2026-12-23).
6. Every element is backed by a paper, a database or common sense, simplest source first.
7. It runs locally on Windows. No Linux-only tools, no Docker needed.
8. No feature flags for behaviour. A setting may change a model name, a limit or a path, never which rules apply.

## Added by Angad on Dec 14-15

9. Every database call and every database check stays. Checks run and record a verdict on the
   element (`checks` in `pathway.json`). They flag and annotate. They never drop anything.
10. `pathway.json` is the one final payload. SBML, the drawing and PWML all read only from it.
11. PWML comes later as a separate layer (`t2pw_slim/pwml/`). It takes the final payload, applies
    the PWML rules and returns a PWML-ready copy plus a list of every change and why. It never
    changes `pathway.json`, the SBML or the drawing.

## Code rules

- Nothing imports `t2pw` (the old package). Copied code carries a comment with its source,
  for example `# from src/t2pw/clean_model/fill/sources.py:209-262 at 7d6d9dce`.
- `t2pw_slim/vendor/` was copied from `src/t2pw/vision/`. It may be edited inside slim; each change is noted in `vendor/__init__.py`.
- Only `config.py` reads the environment.
- No file over 400 lines (vendor excepted).
- Unit tests are offline. They never call OpenRouter, NCBI, Europe PMC, UniProt, ChEBI or Rhea.
