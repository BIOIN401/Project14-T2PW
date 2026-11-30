import asyncio, json, subprocess, time, urllib.request, base64, os, sys, glob
import websockets, numpy as np
from PIL import Image
import io
EDGE = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
B = "C:/t/ws-w12-work/bench/"
PORT = 9342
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
async def main():
    prof = "C:/t/ws-w12-work/edge-profile"
    p = subprocess.Popen([EDGE, "--headless=new", f"--remote-debugging-port={PORT}", f"--user-data-dir={prof}", "--no-first-run", "about:blank"])
    print("edge pid", p.pid, flush=True)
    rows = []
    try:
        for _ in range(50):
            try: tabs = json.load(urllib.request.urlopen(f"http://127.0.0.1:{PORT}/json")); break
            except Exception: time.sleep(0.4)
        tab = [t for t in tabs if t["type"] == "page"][0]
        async with websockets.connect(tab["webSocketDebuggerUrl"], max_size=2**28) as ws:
            c = C(ws); await c.call("Page.enable")
            ids = sorted({os.path.basename(f).split(".")[0] for f in glob.glob(B + "*.png")})
            for k in ids:
                png = Image.open(B + f"{k}.png.png").convert("L") if os.path.exists(B+f"{k}.png.png") else Image.open(B + f"{k}.png").convert("L")
                W, H = png.size; a = np.asarray(png, dtype=np.int16)
                r = {"id": k, "px": [W, H]}
                for mode in ("none", "path", "font"):
                    html = f"<!doctype html><body style='margin:0;background:#fff'><img src='{mode}.svg' style='display:block;width:{W}px;height:{H}px'>"
                    d = B + f"h_{k}_{mode}/"; os.makedirs(d, exist_ok=True)
                    open(d + "index.html", "w").write(html)
                    open(d + f"{mode}.svg", "wb").write(open(B + f"{k}.{mode}.svg", "rb").read())
                    await c.call("Emulation.setDeviceMetricsOverride", width=W, height=H, deviceScaleFactor=1, mobile=False)
                    await c.call("Page.navigate", url="file:///" + d + "index.html")
                    await asyncio.sleep(1.2)
                    s = await c.call("Page.captureScreenshot", format="png", clip={"x": 0, "y": 0, "width": W, "height": H, "scale": 1})
                    im = Image.open(io.BytesIO(base64.b64decode(s["data"]))).convert("L")
                    if mode == "font" or mode == "none": im.save(B + f"{k}.shot_{mode}.png")
                    b = np.asarray(im.resize((W, H)), dtype=np.int16)
                    diff = np.abs(a - b)
                    r[mode] = {"mean": round(float(diff.mean()), 3), "gt64pct": round(float((diff > 64).mean() * 100), 3)}
                print(json.dumps(r), flush=True); rows.append(r)
    finally:
        p.terminate()
    json.dump(rows, open(B + "fidelity.json", "w"), indent=1)
asyncio.run(main())
