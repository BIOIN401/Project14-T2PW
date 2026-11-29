import sys
sys.path.insert(0, "C:/t/ws-search2/src")
sys.stdout.reconfigure(encoding="utf-8")
import sqlite3
from t2pw.web.pathbank import PathBankIndex
P = "C:/t/ws-search2-work/index/pathbank_index.sqlite"
db = sqlite3.connect(P)
print("aliases", db.execute("select count(*), count(distinct norm), sum(strong) from aliases").fetchall())
for al in ["krebs cycle", "tca cycle", "citric acid cycle", "tricarboxylic acid cycle", "cac", "inn", "ban", "clin", "nsaids", "angiotensinogenase", "non selective", "carbamide"]:
    print(al, db.execute("select n.name, a.strong from aliases a join names n on n.id=a.name_id where a.norm=?", (al,)).fetchall())
ix = PathBankIndex(P)
for q in ["krebs cycle", "cac", "inn", "ban", "clin", "nsaids", "non selective", "epinephrine can activate beta", "TCA cycle", "TCA cycle with mistakes", "citric acid cycle"]:
    print(q, [(h.name, h.score) for h in ix.search(q, None, 4)])
