import sys, time, json, os, glob
sys.path.insert(0, "C:/t/ws-w12/src")
from t2pw.render import pathbank
M="C:/t/t2pw-server-data/pathbank-mirror/pwml_markups/"
IS="C:/t/acc-base/docs/pwml_recovery_sprint/pathwhiz_review/IMPORT-SET/"
files = {"PW000779": M+"PW000779.pwml","PW000144":M+"PW000144.pwml","PW000004":M+"PW000004.pwml","PW000140":M+"PW000140.pwml"}
for n in ["C120_PMC10031235_PSAT","C121_PMC9544450","C122_PMC12707518","C122_PMC12914822","C126_PMC13123502","ORCH732_PMC12051542","ORCH734_PMC10055903","ORCH741_PMC12059215","ORCH741_PMC13364408"]:
    files[n]=IS+n+".pwml"
out="C:/t/ws-w12-work/bench/"; os.makedirs(out,exist_ok=True)
rows=[]
for k,f in files.items():
    r={"id":k}
    for mode,fmt,kw in [("png","png",{}),("none","svg",{"svg_text":"none"}),("path","svg",{"svg_text":"path"}),("font","svg",{"svg_text":"font"})]:
        t=time.time()
        try: b=pathbank.render_pwml(f,fmt,structure_budget_s=0,**kw)
        except Exception as e: r[mode]=repr(e)[:80]; continue
        r[mode]={"kb":round(len(b)/1024),"s":round(time.time()-t,2)}
        open(out+f"{k}.{mode}."+fmt,"wb").write(b)
    print(json.dumps(r),flush=True); rows.append(r)
json.dump(rows,open(out+"bench.json","w"),indent=1)
