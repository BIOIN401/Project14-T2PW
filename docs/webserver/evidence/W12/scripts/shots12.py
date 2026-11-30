import asyncio, json, subprocess, sys, time, urllib.request, base64, os
import websockets
EDGE = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
OUT = "C:/t/ws-w12/docs/webserver/evidence/W12/"
os.makedirs(OUT, exist_ok=True)
PORT = 9344
BASE = "http://127.0.0.1:8832"
SID = "87aab82d9a294ee8b3827d8874d4c028"
SVGF = "C:/t/w12-data/work/item-3/attempt-1/out/pathway.svg"
SVGB = "C:/t/w12-data/pathway.svg.hold"
FB = "C:/t/w12-data/work/pathbank_render/PW000144.svg"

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
    async def ev(s, js):
        r = await s.call("Runtime.evaluate", expression=js, awaitPromise=True, returnByValue=True, userGesture=True)
        return r.get("result", {}).get("value")
    async def shot(s, name):
        r = await s.call("Page.captureScreenshot", format="png")
        open(OUT + name, "wb").write(base64.b64decode(r["data"])); print("shot", name, flush=True)
    async def go(s, url):
        await s.call("Page.navigate", url=url)
        for _ in range(150):
            await asyncio.sleep(0.4)
            if await s.ev("!!(document.querySelector('.viewer--on') && document.querySelector('.viewer__img').complete && document.querySelector('.viewer__img').naturalWidth>0)"): break
        await asyncio.sleep(0.8)

STATE = "(()=>{const p=document.querySelector('.viewer__port'),i=document.querySelector('.viewer__img');return JSON.stringify({src:i.getAttribute('src'),cur:i.currentSrc.split('/').slice(-2).join('/'),z:document.querySelector('[data-zoom]').textContent,w:i.offsetWidth,nat:[i.naturalWidth,i.naturalHeight]})})()"

async def variant(c, url, tag, name):
    await c.go(url)
    await c.ev("document.querySelector('.viewer').scrollIntoView()")
    await asyncio.sleep(0.4)
    print(name, tag, "fit", await c.ev(STATE), flush=True); await c.shot(f"{name}-{tag}-fit.png")
    await c.ev("(()=>{const b=document.querySelector('[data-act=in]');for(let i=0;i<6;i++)b.click()})()")
    await asyncio.sleep(0.5)
    await c.ev("(()=>{const p=document.querySelector('.viewer__port');p.scrollLeft=p.scrollWidth*0.30;p.scrollTop=p.scrollHeight*0.30})()")
    await asyncio.sleep(0.6)
    print(name, tag, "zoom", await c.ev(STATE), flush=True); await c.shot(f"{name}-{tag}-zoom4x.png")

async def main():
    prof = "C:/t/ws-w12-work/edge-profile3"
    p = subprocess.Popen([EDGE, "--headless=new", f"--remote-debugging-port={PORT}", f"--user-data-dir={prof}", "--window-size=1440,900", "--no-first-run", "about:blank"])
    print("edge pid", p.pid, flush=True)
    try:
        for _ in range(50):
            try: tabs = json.load(urllib.request.urlopen(f"http://127.0.0.1:{PORT}/json")); break
            except Exception: time.sleep(0.4)
        tab = [t for t in tabs if t["type"] == "page"][0]
        async with websockets.connect(tab["webSocketDebuggerUrl"], max_size=2**28) as ws:
            c = C(ws)
            await c.call("Page.enable"); await c.call("Runtime.enable")
            await c.call("Emulation.setDeviceMetricsOverride", width=1440, height=900, deviceScaleFeactor=1 if False else 1, mobile=False) if False else await c.call("Emulation.setDeviceMetricsOverride", width=1440, height=900, deviceScaleFactor=1, mobile=False)
            # result page: SVG, then PNG (SVG hidden)
            await variant(c, f"{BASE}/job/{SID}/0", "svg", "result")
            os.replace(SVGF, SVGB)
            try: await variant(c, f"{BASE}/job/{SID}/0", "png", "result")
            finally: os.replace(SVGB, SVGF)
            # fallback pathbank page: SVG route, then PNG via an empty marker (the designed fallback)
            if os.path.exists(FB): os.remove(FB)
            await variant(c, f"{BASE}/pathbank/PW000144", "svg", "pathbank-fallback")
            open(FB, "wb").close()
            try: await variant(c, f"{BASE}/pathbank/PW000144", "png", "pathbank-fallback")
            finally: os.remove(FB)
    finally:
        p.terminate()
asyncio.run(main())
