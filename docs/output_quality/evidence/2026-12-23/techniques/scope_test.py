"""Can MetaCyc/KEGG pathway membership (ModelSEED dump) tell an on-pathway step from a neighbour's?

Labelled data: option_a_steps.csv from branch claude/clever-ride-x3wrxy (one reader's verdicts on
UniProt-derived Rhea steps for 24 PathBank-named rows). on + "gold missed step" = belongs; off = neighbour.
No model calls, no network.
"""
import csv, re, sys
sys.path.insert(0, "/home/user/scratch")
from mseed_index import load, pathways_for

GENERIC = set("""biosynthesis synthesis metabolism degradation catabolism anabolism pathway cycle superpathway
and of the a an to from i ii iii iv v vi anaerobic aerobic acid""".split())


def words(name):
    s = re.sub(r"\(.*?\)", " ", (name or "").lower())
    s = re.sub(r"[^a-z0-9]+", " ", s)
    return [w for w in s.split() if w not in GENERIC and len(w) > 2]


def stem(w):
    for suf in ("ation", "ate", "ic", "yl", "e", "s"):
        if w.endswith(suf) and len(w) - len(suf) >= 4:
            return w[: -len(suf)]
    return w


def match(run_name, db_name):
    """The db pathway is about the same subject as the run's name."""
    rw = {stem(w) for w in words(run_name)}
    dw = {stem(w) for w in words(db_name)}
    if not rw or not dw:
        return False
    return bool(rw & dw)


def shared(run_name, db_name):
    return len({stem(w) for w in words(run_name)} & {stem(w) for w in words(db_name)})


def main():
    ext, rxn_of, paths, ecs = load()
    rows = list(csv.DictReader(open("/home/user/scratch/option_a_steps.csv", encoding="utf-8")))
    stats = {}
    detail = []
    for r in rows:
        v = (r["verdict"] or "").strip()
        label = "belongs" if v in ("on", "gold missed step") else "neighbour" if v == "off" else None
        if label is None:
            continue
        pws = pathways_for(rxn_of, paths, r["rhea"].strip())
        names = [n for _, n in pws]
        hit_any = any(match(r["pathway"], n) for n in names)
        best = max((shared(r["pathway"], n) for n in names), default=0)
        key = (label, bool(pws), hit_any)
        stats[key] = stats.get(key, 0) + 1
        detail.append((r["row"], r["pathway"], r["rhea"], label, len(pws), hit_any, best,
                       sorted({n for n in names if match(r["pathway"], n)})[:3]))
    print("label, has ModelSEED pathway rows, name matches -> count")
    for k in sorted(stats):
        print(" ", k, stats[k])
    bel = [d for d in detail if d[3] == "belongs"]
    nei = [d for d in detail if d[3] == "neighbour"]
    print(f"\nbelongs {len(bel)}: covered by dump {sum(1 for d in bel if d[4])}, name match {sum(1 for d in bel if d[5])}")
    print(f"neighbour {len(nei)}: covered by dump {sum(1 for d in nei if d[4])}, name match {sum(1 for d in nei if d[5])}")
    print("\nneighbours that the rule would keep (false positives):")
    for d in nei:
        if d[5]:
            print("  ", d[0], d[1], d[2], d[7])
    print("\nbelongs the rule would dash (false negatives), with dump coverage:")
    for d in bel:
        if not d[5]:
            print("  ", d[0], d[1], d[2], "rows:", d[4])


if __name__ == "__main__":
    main()
