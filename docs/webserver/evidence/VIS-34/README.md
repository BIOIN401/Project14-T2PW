# new1203 run kit (VIS-34)
Topic files: every `*.txt` here (one line `PMCID | pathway | organism`); PICKS.md is ignored.

1. Create the worktree at the tip (sub-manager does this), e.g. `git worktree add C:/t/vis34-live <tip>`.
2. Setup (copies .env, seeds full text into `<tree>/data/rag_index/acquire_cache/fulltext/`, git-ignored). Network, no LLM:
   `"C:/Program Files/Git/bin/bash.exe" C:/t/vis-runs/new1203/setup.sh C:/t/vis34-live`
   Check every line says OK (a FAIL = no cache entry, the run will fetch itself).
3. Legs, through Bash with run_in_background (no trailing `&`):
   `TREE=C:/t/vis34-live OUT=C:/t/vis-runs/new1203-out "C:/Program Files/Git/bin/bash.exe" C:/t/vis-runs/new1203/night.sh`
   Refuses to start without `$TREE/.env`. Prints HEAD and dirty count; resets the two tracked caches after each leg.
   Per leg: log `$OUT/logs/<slug>.log`, wrapper JSON `$OUT/json/<slug>.json`, output `$OUT/legs/<slug>`.
   Progress lines (START/END with LIVE_EXIT, BW_EXIT, RESULT) go to the script's stdout.
4. Pause between legs: `touch $OUT/PAUSE` (rm to resume). End after the current leg: `touch $OUT/STOP`.
   Do not TaskStop mid-leg (leaves queue children); kill by PID if needed.
Seeding alone, any cache root (test): `seed_fulltext.py <tree> <topics-dir> [--cache-dir DIR]`.
