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
C="s.pw_id, s.cached_name, s.cached_species_id sp, p.user_id u, p.status st, p.locked lk, s.rank, s.parent_id par, s.image_status ims, s.updated_at upd, s.created_at cr, s.pwml_markup_file_size pz"
q(f"SELECT s.rank, COUNT(*) n, MIN(s.pw_id) {J} WHERE {P} GROUP BY 1")
q(f"SELECT (s.parent_id=0) par0, COUNT(*) n {J} WHERE {P} GROUP BY 1")
q(f"SELECT {C} {J} WHERE {P} AND (s.cached_name REGEXP 'mistake|practice|replica|test|copy|demo|sandbox|tutorial|example|draft|exercise|homework') AND s.cached_name REGEXP 'TCA|Citric|Glycoly' ORDER BY s.pw_id", 40)
q(f"SELECT COUNT(*) n {J} WHERE {P} AND s.cached_name REGEXP 'mistake|practice|replica|test|copy|demo|sandbox|tutorial|example|draft|exercise|homework'")
q(f"SELECT p.user_id, COUNT(*) n {J} WHERE {P} AND s.cached_name REGEXP 'mistake|practice|replica|copy|sandbox|tutorial|exercise|homework' GROUP BY 1 ORDER BY 2 DESC", 15)
q(f"SELECT {C} {J} WHERE {P} AND s.cached_name LIKE '%%nterobactin%%' ORDER BY s.pw_id", 40)
q(f"SELECT {C} {J} WHERE {P} AND s.cached_name LIKE 'Glycolysis%%' AND s.cached_species_id IN (1,3,18) ORDER BY s.pw_id", 40)
q("SELECT id, name, common_name FROM species WHERE id IN (1,3,4,18,5,6,10,12,17,495)") if False else None
q("SHOW COLUMNS FROM species")
q("SELECT * FROM species WHERE id IN (1,3,18) ")
q(f"SELECT p.user_id, MIN(s.rank) mr, COUNT(*) n, MIN(s.created_at), MAX(s.updated_at) {J} WHERE {P} GROUP BY 1 ORDER BY 3 DESC", 12)
q("SELECT id, login, name FROM users WHERE id IN (11,20,30,103,1008,1429,585,570)") 
conn.close()
