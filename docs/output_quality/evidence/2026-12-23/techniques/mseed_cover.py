"""Would a name-matched MetaCyc pathway (ModelSEED dump) recover gold steps, and how many extras?

For each of the 32 rows of slim/tests/set/set.csv with a gold file: find the MetaCyc pathways whose name
matches the row's pathway name, take their reactions, and score those reactions against the gold steps with
the repo's own key rule (score.py keys, currency ignored). Offline. No model calls.
"""
import collections, csv, glob, json, re, sys

sys.path.insert(0, "/home/user/scratch")
sys.path.insert(0, "/home/user/project14-t2pw/slim/tests/set")
from mseed_index import load  # noqa: E402
from score import CURRENCY, CURRENCY_IDS, norm, loose_name  # noqa: E402
from scope_test import match, words  # noqa: E402

B = "/home/claude/modelseed/modelseeddatabase/Biochemistry"
GOLD = "/home/user/project14-t2pw/slim/tests/gold"


def compound_keys():
    """cpd id -> set of outside keys (ChEBI:n, KEGG C)."""
    out = collections.defaultdict(set)
    with open(f"{B}/Aliases/Unique_ModelSEED_Compound_Aliases.txt", encoding="utf-8") as fh:
        for row in csv.reader(fh, delimiter="\t"):
            if len(row) != 3 or row[0] == "ModelSEED ID":
                continue
            cpd, eid, src = row
            if src == "ChEBI":
                out[cpd].add("CHEBI:" + eid.strip())
            elif src == "KEGG":
                out[cpd].add(eid.strip())
    return out


def compound_names():
    out = collections.defaultdict(set)
    with open(f"{B}/Aliases/Unique_ModelSEED_Compound_Names.txt", encoding="utf-8") as fh:
        for row in csv.reader(fh, delimiter="\t"):
            if len(row) == 3 and row[0] != "ModelSEED ID":
                out[row[0]].add(norm(row[1]))
                out[row[0]].add(loose_name(row[1]))
    return out


def reactions():
    """rxn -> (left cpds, right cpds, ecs, name)."""
    out = {}
    for path in sorted(glob.glob(f"{B}/reaction_*.tsv")):
        with open(path, encoding="utf-8") as fh:
            for r in csv.DictReader(fh, delimiter="\t"):
                st = r.get("stoichiometry") or ""
                left, right = set(), set()
                for part in st.split(";"):
                    f = part.split(":")
                    if len(f) < 3:
                        continue
                    try:
                        coef = float(f[0])
                    except ValueError:
                        continue
                    (left if coef < 0 else right).add(f[1])
                if left and right:
                    out[r["id"]] = (left, right, (r.get("ec_numbers") or "").split("|"), r.get("name") or "")
    return out


def keys_of(cpds, ckeys, cnames):
    """Match keys of one side, currency dropped when the side has anything else."""
    full = {}
    for c in cpds:
        k = ckeys.get(c, set()) | cnames.get(c, set())
        full[c] = k
    main = {c: k for c, k in full.items() if not (k & CURRENCY_IDS or k & {norm(x) for x in CURRENCY})}
    use = main or full
    return set().union(*use.values()) if use else set()


def main():
    ext, rxn_of, paths, ecs = load()
    ckeys, cnames, rxns = compound_keys(), compound_names(), reactions()
    by_path = collections.defaultdict(set)
    for rxn, ps in paths.items():
        for src, name in ps:
            if src == "MetaCyc":
                by_path[name].add(rxn)
    rows = list(csv.DictReader(open("/home/user/project14-t2pw/slim/tests/set/set.csv", encoding="utf-8")))
    tot_gold = tot_found = tot_extra = 0
    print(f"{'row':<14}{'gold':>5}{'found':>6}{'extra':>6}  matched MetaCyc pathways")
    for row in rows:
        gold_file = f"{GOLD}/{row['pathbank']}.json"
        try:
            gold = json.load(open(gold_file, encoding="utf-8"))
        except OSError:
            continue
        names = [n for n in by_path if match(row["name"], n) and len(
            {w for w in words(row['name'])} & {w for w in words(n)}) >= 1]
        # keep only pathways sharing a non-generic word with the row name, and not a huge superpathway
        picked = {n: by_path[n] for n in names if len(by_path[n]) <= 60}
        rset = set().union(*picked.values()) if picked else set()
        gsteps = []
        for g in gold.get("steps", []):
            gi = {norm(x) for x in g.get("inputs", [])} | {str(x).upper() for x in g.get("input_chebi", [])}
            go = {norm(x) for x in g.get("outputs", [])} | {str(x).upper() for x in g.get("output_chebi", [])}
            gi |= {loose_name(x) for x in g.get("inputs", [])}
            go |= {loose_name(x) for x in g.get("outputs", [])}
            gi -= CURRENCY_IDS | {norm(x) for x in CURRENCY}
            go -= CURRENCY_IDS | {norm(x) for x in CURRENCY}
            gsteps.append((gi, go))
        found, matched = set(), set()
        for rxn in rset:
            if rxn not in rxns:
                continue
            left, right, _, _ = rxns[rxn]
            lk, rk = keys_of(left, ckeys, cnames), keys_of(right, ckeys, cnames)
            for i, (gi, go) in enumerate(gsteps):
                if (gi & lk and go & rk) or (gi & rk and go & lk):
                    found.add(i)
                    matched.add(rxn)
        extra = len([r for r in rset if r in rxns]) - len(matched)
        tot_gold += len(gsteps)
        tot_found += len(found)
        tot_extra += max(extra, 0)
        print(f"{row['key']:<14}{len(gsteps):>5}{len(found):>6}{extra:>6}  " + "; ".join(sorted(picked)[:3])[:90])
    print(f"\ntotal gold {tot_gold}, found by matched MetaCyc pathways {tot_found}, other reactions brought in {tot_extra}")


if __name__ == "__main__":
    main()
