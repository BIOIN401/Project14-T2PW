"""Read-only: print PathBank's own steps for a pathway, for comparing a FINISHED run. Saves nothing.

    python C:/t/slimfetch/cmp/pb_steps.py find "Glycolysis"        # list public accessions whose name contains it
    python C:/t/slimfetch/cmp/pb_steps.py steps PW000001            # print the reactions of one accession

Run from slim/ with the slim venv. Login comes from slim/.env through config.load; it is never printed.
"""
import json
import sys
from pathlib import Path

SLIM = Path("C:/Users/Angad/Desktop/SummerBIOIN/Project14-T2PW/slim")
sys.path.insert(0, str(SLIM / "tests" / "set"))
sys.path.insert(0, str(SLIM))
from gold_from_db import build  # noqa: E402
from t2pw_slim import config  # noqa: E402
from t2pw_slim.lookup import pathbank_db  # noqa: E402


def main() -> None:
    mode, arg = sys.argv[1], sys.argv[2]
    try:
        q = pathbank_db.connect(config.load(SLIM / ".env"))
        if q is None:
            raise SystemExit("no PathBank login configured")
        if mode == "cols":
            for r in q("SELECT column_name FROM information_schema.columns WHERE table_name=%s", (arg,)):
                print(list(r.values())[0])
            return
        if mode == "find":
            rows = q("SELECT pw_id, cached_name, named_for_type FROM super_pathway_visualizations WHERE "
                     "private_pathway=0 AND LOWER(cached_name) LIKE LOWER(%s) ORDER BY pw_id LIMIT 60", (f"%{arg}%",))
            for r in rows:
                print(r["pw_id"], "|", r["named_for_type"], "|", r["cached_name"])
            print(f"{len(rows)} matches")
        else:
            g = build(q, arg)
            for i, s in enumerate(g["steps"], 1):
                print(f"{i}. {' + '.join(s['inputs'])} -> {' + '.join(s['outputs'])}  [{'; '.join(s['enzymes'])}]")
            print(json.dumps({"pw": arg, "name": g["name"], "reactions": len(g["steps"])}))
    except SystemExit:
        raise
    except Exception as e:  # noqa: BLE001 - type only: a traceback could carry the host or user
        raise SystemExit(f"database error ({type(e).__name__})")


if __name__ == "__main__":
    main()
