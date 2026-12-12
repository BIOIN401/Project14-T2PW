import re,sys
lab=sys.argv[1]
t=open("C:/t/vis-runs/out/oq/%s/artemisinin/served.sbml"%lab,encoding="utf-8").read()
for m in re.finditer(r'<species id="([^"]+)"[^>]*? name="([^"]*)" compartment="([^"]+)".*?</species>',t,re.S):
    if "Known place" in m.group(0) or "knownPlace" in m.group(0):
        print(m.group(1),m.group(2),m.group(3),re.findall(r"Known place: [^<]*|<t2pw:knownPlace>[^<]*",m.group(0)))
import glob
for f in glob.glob("C:/t/vis-runs/out/oq/%s/artemisinin/*.svg"%lab):
    s=open(f,encoding="utf-8").read()
    print(f.split("/")[-1], re.findall(r"<title>([^<]*known place[^<]*)</title>",s))
