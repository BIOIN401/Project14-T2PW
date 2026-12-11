"""crop.py <in.png> <out.png> x0 y0 x1 y1 [maxw]"""
import sys
from PIL import Image
Image.MAX_IMAGE_PIXELS = None
im = Image.open(sys.argv[1]).convert("RGB")
x0, y0, x1, y1 = (int(v) for v in sys.argv[3:7])
c = im.crop((x0, y0, min(x1, im.width), min(y1, im.height)))
mw = int(sys.argv[7]) if len(sys.argv) > 7 else 1800
if c.width > mw:
    c = c.resize((mw, int(c.height * mw / c.width)), Image.LANCZOS)
c.save(sys.argv[2])
print(im.size, c.size)
