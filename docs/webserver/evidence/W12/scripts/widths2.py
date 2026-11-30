import asyncio, json, subprocess, time, urllib.request, os, sys
import websockets
EDGE = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
B = "C:/t/ws-w12-work/bench/"; PORT = 9343
class C:
    def __init__(s, ws): s.ws, s.n = ws, 0
    async def call(s, m, **p):
        s.n += 1; i = s.n
        await s.ws.send(json.dumps({"id": i, "method": m, "params": p}))
        while True:
            r = json.loads(await s.ws.recv())
            if r.get("id") == i:
                if "error" in r: raise RuntimeError(r["error"])
                return r["result"]
JS = """(async()=>{const out={};for(const m of ['none','font','noface']){const t=await (await fetch(m+'.svg')).text();const d=document.createElement('div');d.innerHTML=t;document.body.appendChild(d);await document.fonts.ready;await new Promise(r=>setTimeout(r,500));
out[m]=[...d.querySelectorAll('text')].map(e=>e.getBBox().width);d.remove();}
return JSON.stringify({font_loaded:[...document.fonts].map(f=>f.family+f.weight+f.status)})+'|'+JSON.stringify(out)})()"""
async def main():
    p = subprocess.Popen([EDGE, "--headless=new", f"--remote-debugging-port={PORT}", "--allow-file-access-from-files", f"--user-data-dir=C:/t/ws-w12-work/edge-profile2", "--no-first-run", "about:blank"])
    try:
        for _ in range(50):
            try: tabs = json.load(urllib.request.urlopen(f"http://127.0.0.1:{PORT}/json")); break
            except Exception: time.sleep(0.4)
        tab = [t for t in tabs if t["type"] == "page"][0]
        async with websockets.connect(tab["webSocketDebuggerUrl"], max_size=2**28) as ws:
            c = C(ws); await c.call("Page.enable"); await c.call("Runtime.enable")
            for k in ["PW000144","C122_PMC12707518","PW000779"]:
                d = B + f"w_{k}/"; os.makedirs(d, exist_ok=True)
                for m in ("none","font"): open(d+m+".svg","wb").write(open(B+f"{k}.{m}.svg","rb").read())
                import re as _r; open(d+"noface.svg","w",encoding="utf-8").write(_r.sub(r"<style type=.text/css.>@font-face.*?</style>","",open(B+f"{k}.font.svg",encoding="utf-8").read(),flags=_r.S))
                open(d+"i.html","w").write("<!doctype html><body>")
                await c.call("Page.navigate", url="file:///"+d+"i.html"); await asyncio.sleep(0.8)
                r = await c.call("Runtime.evaluate", expression=JS, awaitPromise=True, returnByValue=True)
                v = r["result"].get("value")
                if not v: print(k, r); continue
                a, b = v.split("|"); w = json.loads(b)
                n = [x for x in zip(w["noface"], w["font"]) if x[1] > 0]
                ratios = sorted(x/y for x,y in n)
                print(k, a, "texts", len(n), "noface/font width ratio min %.3f median %.3f max %.3f; >1.05: %d" % (ratios[0], ratios[len(ratios)//2], ratios[-1], sum(r>1.05 for r in ratios)), flush=True)
    finally: p.terminate()
asyncio.run(main())
