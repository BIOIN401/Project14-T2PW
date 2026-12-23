"""Build {external reaction id -> set of pathway names} from the ModelSEED biochemistry dump."""
import collections, csv, json, re, sys

A = "/home/claude/modelseed/modelseeddatabase/Biochemistry/Aliases"


def load():
    ext = collections.defaultdict(set)   # rxn -> external ids we care about
    rxn_of = collections.defaultdict(set)  # external id -> rxn
    with open(f"{A}/Unique_ModelSEED_Reaction_Aliases.txt", encoding="utf-8") as fh:
        for row in csv.reader(fh, delimiter="\t"):
            if len(row) != 3 or row[0] == "ModelSEED ID":
                continue
            rxn, eid, src = row
            if src == "Rhea":
                key = "RHEA:" + eid.strip()
            elif src == "KEGG":
                key = eid.strip()
            elif src == "MetaCyc":
                key = "MC:" + eid.strip()
            else:
                continue
            ext[rxn].add(key)
            rxn_of[key].add(rxn)
    paths = collections.defaultdict(set)   # rxn -> pathway names
    with open(f"{A}/Unique_ModelSEED_Reaction_Pathways.txt", encoding="utf-8") as fh:
        for row in csv.reader(fh, delimiter="\t"):
            if len(row) != 3 or row[0] == "ModelSEED ID":
                continue
            rxn, name, src = row
            paths[rxn].add((src, name.strip()))
    ecs = collections.defaultdict(set)
    with open(f"{A}/Unique_ModelSEED_Reaction_ECs.txt", encoding="utf-8") as fh:
        for row in csv.reader(fh, delimiter="\t"):
            if len(row) == 3 and row[0] != "ModelSEED ID":
                ecs[row[0]].add(row[1].strip())
    return ext, rxn_of, paths, ecs


def pathways_for(rxn_of, paths, key):
    out = set()
    for r in rxn_of.get(key, ()):
        out |= paths.get(r, set())
    return out


if __name__ == "__main__":
    ext, rxn_of, paths, ecs = load()
    print("rxn with pathway rows:", len(paths))
    print("rhea keys:", sum(1 for k in rxn_of if k.startswith("RHEA:")))
    print("kegg keys:", sum(1 for k in rxn_of if k.startswith("R") and not k.startswith("RHEA")))
    for k in sys.argv[1:]:
        print(k, sorted(pathways_for(rxn_of, paths, k))[:12])
