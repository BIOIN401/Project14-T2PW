import itertools, os, sys, traceback
sys.path.insert(0, os.path.join(sys.argv[1], "tests"))
os.environ["T2PW_CONSOLIDATION"] = "1"; os.environ["T2PW_OFFLINE_CURATOR"] = "1"
import test_oq_41_fold_enzymeless as T
fails = total = 0
for n in sorted(dir(T)):
    f = getattr(T, n)
    if not n.startswith("test_") or not callable(f):
        continue
    marks = [m for m in getattr(f, "pytestmark", []) if m.name == "parametrize"]
    axes = []
    for m in marks:
        names = [x.strip() for x in m.args[0].split(",")]
        for val in m.args[1]:
            pass
        axes.append([dict(zip(names, v if len(names) > 1 else (v,))) for v in m.args[1]])
    combos = [dict(itertools.chain.from_iterable(d.items() for d in c)) for c in itertools.product(*axes)] if axes else [{}]
    for kw in combos:
        total += 1
        try:
            f(**kw)
        except Exception as e:
            fails += 1
            print("FAIL", n, {k: str(v)[:50] for k, v in kw.items()}, type(e).__name__)
print("total", total, "fails", fails)
