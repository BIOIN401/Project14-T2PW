import re, subprocess, sys
from pathlib import Path
from PIL import Image
Image.MAX_IMAGE_PIXELS = None
W = Path(sys.argv[1]); OUT = Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=True)
EDGE = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
for n in sys.argv[3:]:
    svg = W / n / "pathway.svg"
    vb = re.search(r'viewBox="0 0 (\d+) (\d+)"', svg.read_text(encoding="utf-8")[:3000])
    w, h = int(vb.group(1)), int(vb.group(2))
    png = OUT / f"row{n}.png"
    cmd = [EDGE, "--headless=new", "--disable-gpu", f"--user-data-dir={OUT / 'profile'}", "--hide-scrollbars",
           "--force-device-scale-factor=1", f"--window-size={w},{h + 120}", f"--screenshot={png}", svg.as_uri()]
    try:
        r = subprocess.run(cmd, timeout=90, capture_output=True)
    except subprocess.TimeoutExpired:
        print(n, "TIMEOUT"); continue
    if not png.exists():
        print(n, "no png", r.returncode); continue
    im = Image.open(png).convert("RGB")
    im = im.crop((0, 0, w, min(h, im.height)))
    im.save(png)
    s = min(1.0, 1800 / max(im.size))
    ov = im.resize((int(im.width * s), int(im.height * s)), Image.LANCZOS)
    ov.save(OUT / f"row{n}_ov.png")
    print(n, im.size, "ok")
