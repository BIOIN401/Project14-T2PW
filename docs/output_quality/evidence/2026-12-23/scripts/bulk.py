import sys
from fx import F
f = F()
for p in sys.argv[1:]:
    t = f.get_text("https://rest.kegg.jp/" + p) or ""
    print(p, len(t.splitlines()), t[:160].replace("\n", " / "), flush=True)
