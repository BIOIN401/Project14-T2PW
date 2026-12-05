"""poscheck.py: first speciesGlyph boxes of the served SBML (layout coordinates = SVG node boxes, proven by p2_proof) for the SBMLNetwork positions reported."""
import xml.etree.ElementTree as ET
L = "http://www.sbml.org/sbml/level3/version1/layout/version1"
for slug in ("biotin", "menaquinone"):
    root = ET.parse("C:/t/vis-runs/scratch/sm-r2/vis37/p2/final/%s.sbml" % slug).getroot()
    first = next(root.iter("{%s}layout" % L))
    out = []
    for g in list(first.iter("{%s}speciesGlyph" % L))[:5]:
        bb = g.find("{%s}boundingBox" % L)
        p, d = bb.find("{%s}position" % L), bb.find("{%s}dimensions" % L)
        out.append([round(float(p.get("{%s}x" % L)), 1), round(float(p.get("{%s}y" % L)), 1), round(float(d.get("{%s}width" % L)), 1), round(float(d.get("{%s}height" % L)), 1)])
    print(slug, out)
