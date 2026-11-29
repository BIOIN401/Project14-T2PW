import sys
sys.path.insert(0, "C:/t/ws-search2/src")
sys.stdout.reconfigure(encoding="utf-8")
import sqlite3
from t2pw.web.pathbank import PathBankIndex
ix = PathBankIndex("C:/t/ws-search2-work/index/pathbank_index.sqlite")
for q, sp in [("TCA cycle", None), ("TCA cycle", [3]), ("krebs cycle", None), ("citric acid cycle", None), ("tricarboxylic acid cycle", None),
              ("glycolysis", None), ("glycolysis", [18]), ("enterobactin biosynthesis", None), ("enterobactin biosynthesis", [3]), ("urea cycle", None),
              ("TCA cycle with mistakes", None), ("tca cycle practice", None), ("embden meyerhof pathway", None), ("pentose phosphate pathway", None)]:
    print(q, sp)
    for h in ix.search(q, sp, 3):
        print("   ", h.pw_id, h.name, "sp", h.species_id, "score", h.score, "rank", h.rank, "upd", h.updated, "pwml", h.has_pwml, "svg", h.has_svg, "n", h.organisms)
db = sqlite3.connect("C:/t/ws-search2-work/index/pathbank_index.sqlite")
print(db.execute("select * from meta").fetchall())
print("aliases", db.execute("select count(*), count(distinct name_id) from aliases").fetchall())
for r in db.execute("select a.norm, n.name from aliases a join names n on n.id=a.name_id where n.norm in ('tca cycle','glycolysis','urea cycle','pentose phosphate pathway','citric acid cycle') limit 30"): print("  ", r)
for r in db.execute("select a.norm, n.name from aliases a join names n on n.id=a.name_id order by random() limit 25"): print("  ", r)
print(db.execute("select rank, count(*), sum(has_pwml), sum(has_svg) from pathways group by 1").fetchall())
