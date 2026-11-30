import sqlite3, shutil, os, sys, time
sys.path.insert(0, "C:/t/ws-w12/src")
os.environ["T2PW_STRUCTURE_CACHE"] = "C:/t/t2pw-server-data/structcache"
D = "C:/t/w12-data"
src = sqlite3.connect("file:C:/t/w11-data/jobs.sqlite?mode=ro", uri=True)
dst = sqlite3.connect(D + "/jobs.sqlite"); src.backup(dst)
for t, in dst.execute("select name from sqlite_master where type='table'").fetchall():
    cols = [r[1] for r in dst.execute(f"pragma table_info({t})")]
    for col in cols:
        for a, b in (("C:\\t\\w11-data", "C:\\t\\w12-data"), ("C:\t\w11-data", "C:\t\w12-data"), ("C:/t/w11-data", "C:/t/w12-data")):
            dst.execute(f"update {t} set {col}=replace(cast({col} as text),?,?) where cast({col} as text) like ?", (a, b, "%" + a + "%"))
dst.commit(); dst.close()
shutil.rmtree(D + "/work/item-3", ignore_errors=True)
shutil.copytree("C:/t/w11-data/work/item-3", D + "/work/item-3")
shutil.copy("C:/t/w11-data/rk", D + "/rk")
shutil.copy("C:/t/w11-data/idx.sqlite", D + "/idx.sqlite")
from pathlib import Path
from t2pw.service import pathway
out = Path(D + "/work/item-3/attempt-1/out")
pwml = out / "pathway.review_required.pwml"
t = time.time(); png = pathway._pathbank_png(pwml) if False else None
from t2pw.render import pathbank
png = pathbank.render_pwml(pwml, "png", structure_budget_s=0)
svg = pathway._pathbank_svg(pwml)
(out / "pathway.png").write_bytes(png)
pathway._write_svg(out / pathway.IMAGE_SVG_NAME, svg)
(out / pathway.PATHBANK_MARKER).touch()
print("png", len(png), "svg", len(svg or b""), time.time() - t)
