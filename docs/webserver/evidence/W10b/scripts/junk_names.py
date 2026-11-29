import sys, runpy
sys.path.insert(0, "C:/t/ws-search2/src")
sys.stdout.reconfigure(encoding="utf-8")
from dotenv import load_dotenv
load_dotenv(dotenv_path="C:/Users/Angad/Desktop/SummerBIOIN/Project14-T2PW/.env", override=False)
import importlib.util, pymysql.cursors
spec = importlib.util.spec_from_file_location("exp", "C:/t/ws-search2/scripts/webserver/export_pathbank_index.py")
exp = importlib.util.module_from_spec(spec); spec.loader.exec_module(exp)
from t2pw.web.pathbank import is_junk
from t2pw.bench.eval_v2.pathbank_gold import connect
conn = connect()
cur = conn.cursor(pymysql.cursors.SSDictCursor)
n = 0
print("pw_id\tname\tspecies_id\thas_files\trank")
for r in exp.rows(cur):
    n += 1
    if is_junk(r["name"] or ""):
        print(f'{r["pw_id"]}\t{r["name"]}\t{r["species_id"]}\t{int(bool(r["has_pwml"] or r["has_svg"]))}\t{r["rank"]}')
print("rows scanned:", n)
conn.close()
