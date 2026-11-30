import sys
from lxml import etree
L=lambda e:e.tag.rsplit("}",1)[-1] if isinstance(e.tag,str) else ""
def h(p):
    r=etree.parse(p,etree.XMLParser(recover=True,huge_tree=True)).getroot()
    return {e.findtext("id"):e.findtext("hidden") for e in r.iter() if L(e)=="edge"}
a,b=h(sys.argv[1]),h(sys.argv[2])
print(len(a),len(b),{k:(a.get(k),b.get(k)) for k in set(a)|set(b) if a.get(k)!=b.get(k)})
