"""Run the worktree's refresh_short_names against the DB (connection from the main checkout's .env, never printed)."""
import importlib.util, sys
from pathlib import Path
sys.path.insert(0, "C:/Users/Angad/Desktop/SummerBIOIN/Project14-T2PW/src")
from t2pw.mapping.map_ids import PathBankDbResolver
spec = importlib.util.spec_from_file_location("rsn", "C:/t/vis13/src/t2pw/mapping/refresh_short_names.py")
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
d = m.refresh(Path("C:/t/vis13/data/pathbank_short_names.json"), db=PathBankDbResolver.from_env())
print({n: len(d[n]) for n in ("not_synonym", "owned", "shared", "curated")})
