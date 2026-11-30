import sqlite3, json
c = sqlite3.connect("C:/t/w12-data/jobs.sqlite")
def fix(o):
    if isinstance(o, str): return o.replace("w11-data", "w12-data")
    if isinstance(o, list): return [fix(x) for x in o]
    if isinstance(o, dict): return {k: fix(v) for k, v in o.items()}
    return o
for i, j in c.execute("select id, result_json from items").fetchall():
    c.execute("update items set result_json=? where id=?", (json.dumps(fix(json.loads(j))), i))
c.commit()
print(c.execute("select count(*) from items where result_json like '%w11-data%'").fetchone())
