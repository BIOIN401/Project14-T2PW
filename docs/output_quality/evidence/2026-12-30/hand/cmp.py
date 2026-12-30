"""cmp.py <idea> <rows file>: old1, old2 against <idea>1, <idea>2. Per name the whole-pathway counts, then W1 W3 W4's lists. Written before any run.
Gained: confirmed in both new runs and in neither old one; lost the other way round. blind.txt mixes both without the side; key.txt holds the side."""
import hashlib, json, os, sys
from pathlib import Path
T = os.environ["PYTHONPATH"].split(os.pathsep)[0]
sys.path[:0] = ["C:/t/slimfetch/j290", T, T + "/tests/set"]
src = open("C:/t/slimfetch/j307/count.py", encoding="utf-8").read()
exec(src[:src.index("\nres = {}")])  # one(path): job 307's counts of one file
c295 = open("C:/t/plant50/t295/cmp.py", encoding="utf-8").read()
exec(c295[c295.index("def steps(j)"):c295.index("gain, lose, some")])  # steps(j): confirmed steps by molecule
X, D = sys.argv[1], Path("C:/t/plant50/ideas")
ROWS = [l.split("|") for l in open(sys.argv[2], encoding="utf-8").read().splitlines() if l.strip()]
ARMS = ("old1", "old2", X + "1", X + "2")
blind, key, tot = [], [], {"W1": [0, 0], "W3": [0, 0], "gained": 0, "lost": 0, "one run only": 0}
print("name | per arm: confirmed/faded title pieces repeats no-place papers")
for n, _, name, *_ in ROWS:
    ps = [D / a / "runs" / n / "pathway.json" for a in ARMS]
    if not all(p.is_file() for p in ps):
        print(n, name, "MISSING", [a for a, p in zip(ARMS, ps) if not p.is_file()]); continue
    o = [one(p) for p in ps]
    print(n, name, *(f"\n   {a:6s} {r['solid']}/{r['faded']} {r['title']}, {r['pieces']} piece(s), {r['repeats']} rep, {r['noplace']} no place, {r['papers']} papers" for a, r in zip(ARMS, o)))
    for side in (0, 1):
        two = o[2 * side:2 * side + 2]
        made = all(r["title"] == "made" for r in two)
        tot["W1"][side] += made
        tot["W3"][side] += made and all(r["pieces"] == 1 for r in two)
    s = [steps(json.loads(p.read_text(encoding="utf-8"))) for p in ps]
    old, new = set(s[0]) | set(s[1]), set(s[2]) | set(s[3])
    for k in old ^ new:
        both = k in s[2] and k in s[3] or k in s[0] and k in s[1]
        what = ("gained" if k in new else "lost") if both else "one run only"
        tot[what] += 1
        t = next(v[k] for v in s if k in v)
        h = hashlib.sha1(f"{n}{t}".encode()).hexdigest()[:6]
        blind.append(f"{h} | {name} | {t.rsplit(' | ', 1)[0]}"); key.append(f"{h} {what} {'new' if k in new else 'old'} {n} {t.rsplit(' | ', 1)[1]}")
print(tot)
(D / f"blind_{X}.txt").write_text("\n".join(sorted(blind)), encoding="utf-8")
(D / f"key_{X}.txt").write_text("\n".join(sorted(key)), encoding="utf-8")
