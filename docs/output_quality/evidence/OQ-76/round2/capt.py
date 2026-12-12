"""capt.py <label>...: what the step captions (place / merge / note badges) hide in auto.svg: arrowheads and "or" pills under a caption's rect"""
import re,sys,glob,os
sys.stdout.reconfigure(encoding="utf-8")
for lab in sys.argv[1:]:
    tot=0
    for f in sorted(glob.glob("C:/t/vis-runs/out/oq/%s/*/auto.svg"%lab)):
        s=open(f,encoding="utf-8").read(); out=[]; n=0
        for v in re.split(r'(?=<g class="view)',s):  # each view on its own when the svg holds two
            caps=[tuple(map(float,m)) for m in re.findall(r'class="badge[^"]*"><rect x="([\d.-]+)" y="([\d.-]+)" width="([\d.]+)" height="([\d.]+)"',v)]
            n+=len(caps)
            ends=[]
            for m in re.finditer(r'<path class="e (\w+)[^"]*" data-p="([^"]*)"[^>]* d="([^"]*)"[^>]*marker-end="url\(#(\w+)\)"',v):
                p=re.findall(r'(-?[\d.]+),(-?[\d.]+)',m[3]); (ax,ay),(x,y)=[tuple(map(float,q)) for q in p[-2:]]
                d=((x-ax)**2+(y-ay)**2)**.5 or 1; ends.append((m[1]+":"+m[2]+":"+m[4],x-4*(x-ax)/d,y-4*(y-ay)/d))
            ors=[("or:"+a,float(x)+float(w)/2,float(y)+7) for a,x,y,w in re.findall(r'<g class="cpill alt"[^>]*data-p="([^"]*)"[^>]*><rect x="([\d.-]+)" y="([\d.-]+)" width="([\d.]+)"',v)]
            for cx,cy,w,h in caps:
                for k,x,y in ends+ors:
                    if cx<=x<=cx+w and cy-3<=y<=cy+h+3: out.append(k)
        tot+=len(out); print(lab,os.path.basename(os.path.dirname(f)),"captions",n,"hides",sorted(set(out)))
