import asyncio, json, subprocess, time, urllib.request, base64
import websockets
EDGE = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
PORT = 9345; OUT = "C:/t/ws-w12/docs/webserver/evidence/W12/"
async def main():
    p = subprocess.Popen([EDGE, "--headless=new", f"--remote-debugging-port={PORT}", "--user-data-dir=C:/t/ws-w12-work/edge-profile4", "--window-size=1200,900", "--no-first-run", "about:blank"])
    try:
        for _ in range(50):
            try: tabs = json.load(urllib.request.urlopen(f"http://127.0.0.1:{PORT}/json")); break
            except Exception: time.sleep(0.4)
        tab = [t for t in tabs if t["type"] == "page"][0]
        async with websockets.connect(tab["webSocketDebuggerUrl"], max_size=2**28) as ws:
            n = 0; logs = []
            async def call(m, **pp):
                nonlocal n; n += 1; i = n
                await ws.send(json.dumps({"id": i, "method": m, "params": pp}))
                while True:
                    r = json.loads(await ws.recv())
                    if r.get("method") in ("Log.entryAdded", "Runtime.consoleAPICalled", "Network.loadingFailed"): logs.append(r)
                    if r.get("id") == i: return r.get("result")
            await call("Page.enable"); await call("Log.enable"); await call("Network.enable")
            for name, url in (("toplevel-svg-fallback", "http://127.0.0.1:8832/pathbank/PW000144/diagram.svg"), ("toplevel-svg-result", "http://127.0.0.1:8832/job/87aab82d9a294ee8b3827d8874d4c028/0/file/svg")):
                logs.clear()
                await call("Page.navigate", url=url); await asyncio.sleep(3)
                s = await call("Page.captureScreenshot", format="png")
                open(OUT + name + ".png", "wb").write(base64.b64decode(s["data"]))
                print(name, "log events:", [json.dumps(l)[:200] for l in logs][:5])
    finally: p.terminate()
asyncio.run(main())
