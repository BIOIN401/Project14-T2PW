"""snw_render.py <sbml> <png>: load the served SBML with SBMLNetwork 0.5.12 (its own layout, no auto-layout), report what it read, draw a PNG.
Run with C:/t/fmt-venv/Scripts/python.exe -I."""
import json
import sys
import warnings

import sbmlnetwork

src, png = sys.argv[1], sys.argv[2]
warnings.simplefilter("ignore")
net = sbmlnetwork.load(src)
lib = net.libsbmlnetwork
res = {"layouts": lib.getNumLayouts(), "local_render": lib.getNumLocalRenderInformation(), "global_render": lib.getNumGlobalRenderInformation(),
       "canvas": [lib.getCanvasWidth(), lib.getCanvasHeight()]}
for name, fn in (("species", "get_species_list"), ("reactions", "get_reactions_list"), ("compartments", "get_compartments_list")):
    try:
        lst = getattr(net, fn)()
        res[name] = len(lst)
    except Exception as e:  # noqa: BLE001
        res[name + "_err"] = repr(e)[:200]
try:
    sp = net.get_species_list()
    res["species_positions_first5"] = [list(p) for p in sp.get_positions()[:5]]
    res["species_sizes_first5"] = [list(p) for p in sp.get_sizes()[:5]]
except Exception as e:  # noqa: BLE001
    res["pos_err"] = repr(e)[:200]
net.draw(png)
print(json.dumps(res, default=str))
