import sys
sys.path.insert(0, "C:/t/ws-search2/src")
sys.stdout.reconfigure(encoding="utf-8")
from dotenv import load_dotenv
load_dotenv(dotenv_path="C:/Users/Angad/Desktop/SummerBIOIN/Project14-T2PW/.env", override=False)
from t2pw.bench.eval_v2.pathbank_gold import connect
conn = connect(); cur = conn.cursor()
def q(s, n=25):
    cur.execute(s); print("##", s[:220])
    for r in cur.fetchall()[:n]: print("  ", str(r)[:300])
q("SELECT element_type, COUNT(*) FROM names GROUP BY 1")
q("SELECT n.text, n.element_id FROM names n WHERE n.element_type IN ('Pathway','SuperPathwayVisualization') LIMIT 10")
q("SELECT COUNT(*) FROM pathway_propagations")
q("SELECT pp.species_id, pp.super_pathway_visualization_id, s.pw_id, s.cached_name FROM pathway_propagations pp JOIN super_pathway_visualizations s ON s.id=pp.super_pathway_visualization_id LIMIT 5")
q("SELECT LEFT(cached_description,200) d FROM super_pathway_visualizations WHERE pw_id IN ('PW000779','PW000005')")
conn.close()
