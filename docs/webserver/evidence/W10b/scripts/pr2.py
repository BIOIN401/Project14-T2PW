import sys
sys.path.insert(0, "C:/t/ws-search2/src")
sys.stdout.reconfigure(encoding="utf-8")
from dotenv import load_dotenv
load_dotenv(dotenv_path="C:/Users/Angad/Desktop/SummerBIOIN/Project14-T2PW/.env", override=False)
from t2pw.bench.eval_v2.pathbank_gold import connect
conn = connect(); cur = conn.cursor()
def q(s, n=60):
    cur.execute(s); print("##", s[:200])
    for r in cur.fetchall()[:n]: print("  ", r)
P = "s.named_for_type='Pathway' AND s.private_pathway=0 AND s.export=1 AND s.pw_id IS NOT NULL"
J = "FROM super_pathway_visualizations s JOIN pathways p ON p.id=s.named_for_id"
q(f"SELECT p.status, p.locked, COUNT(*) n {J} WHERE {P} GROUP BY 1,2")
q(f"SELECT p.user_id, COUNT(*) n {J} WHERE {P} GROUP BY 1 ORDER BY 2 DESC", 15)
q(f"SELECT s.image_status, COUNT(*) n {J} WHERE {P} GROUP BY 1")
q(f"SELECT (p.primary_spv=s.id) prim, COUNT(*) n {J} WHERE {P} GROUP BY 1")
q(f"SELECT (p.example_id IS NOT NULL) ex, COUNT(*) n {J} WHERE {P} GROUP BY 1")
q(f"SELECT (s.pwml_markup_file_name IS NOT NULL) pwml, (s.full_vector_image_file_name IS NOT NULL) fv, (s.simple_vector_image_file_name IS NOT NULL) sv, COUNT(*) n {J} WHERE {P} GROUP BY 1,2,3")
q(f"SELECT s.pw_id, s.smpdb_id, s.cached_name, s.cached_species_id sp, p.user_id u, p.status st, p.locked lk, (p.primary_spv=s.id) prim, s.image_status ims, s.updated_at upd, s.created_at cr, s.pwml_markup_file_size pz, s.full_vector_image_file_size fz, s.rank, s.parent_id {J} WHERE {P} AND (s.cached_name LIKE '%%TCA%%' OR s.cached_name LIKE '%%Tricarb%%' OR s.cached_name LIKE '%%Citric Acid Cycle%%') ORDER BY s.pw_id", 120)
q("SHOW COLUMNS FROM users")
q(f"SELECT s.user_id su, p.user_id pu, COUNT(*) n {J} WHERE {P} GROUP BY 1,2 ORDER BY 3 DESC", 12)
conn.close()
