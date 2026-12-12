"""Resolve the conflict hunks of output_checks.py and the two tests in the OQ-50 trial tree (scratch only)."""
import re
import sys

root = sys.argv[1]
pat = re.compile(r"<<<<<<< HEAD\n(.*?)=======\n(.*?)>>>>>>> oq/OQ-70-sbml\n", re.S)


def go(rel, resolvers):
    p = root + "/" + rel
    src = open(p, encoding="utf-8").read()
    hunks = pat.findall(src)
    assert len(hunks) == len(resolvers), (rel, len(hunks))
    it = iter(zip(hunks, resolvers))
    out = pat.sub(lambda m: (lambda hr: hr[1](*hr[0]))(next(it)), src)
    open(p, "w", encoding="utf-8", newline="").write(out)
    print(rel, "ok")


def oc(head, mine):
    # modifiers expression from OQ-70, the link's species ends from OQ-50
    m = mine.split("    inter = ")[0]
    inter = head.split("\n", 1)[1]  # drop OQ-50's modifiers line (OQ-70's replaces it)
    return m + "    inter = " + inter.split("    inter = ")[1] if "    inter = " in inter else m + inter


def oc2(head, mine):
    mods = mine.split("    inter = ")[0]
    inter_head = "    inter = " + head.split("    inter = ")[1]
    return mods + inter_head


go("src/t2pw/vision/checks/output_checks.py", [oc2])


def t30a(head, mine):
    return '''    # OQ-50 (one node per entity per place, a link's end is drawn) + OQ-70: IdleProt is an interaction endpoint and the inhibitor of EnzV (which catalyses r1), so it has
    # a species and a reaction uses it: it is no unused entity (was: no species, listed with "Idle" and "Idle complex")
    assert species(root, "Idle") == [] and len(species(root, "IdleProt")) == 1 and species(root, "Idle complex") == []
'''


def t30b(head, mine):
    return '''    ix = [i for i in root.iter(TW + "interaction")][0]  # IdleProt has a species now: the link ends on it (OQ-50) and says where it was written (OQ-70)
    assert ix.get("source") and ix.get("sourceName") == "IdleProt" and ix.get("target") and ix.get("sourceSpecies") and ix.get("modifierOn") == "r_1"
'''


go("tests/test_vis30_sbml_export.py", [t30a, t30b])


def tvc(head, mine):
    return mine.replace(
        '''    cut = re.sub(r'<t2pw:entity name="heme"[^>]*?(?:/>|>.*?</t2pw:entity>)', "", cut, count=1, flags=re.S)
''',
        '''    cut = re.sub(r'<t2pw:entity name="heme"[^>]*?(?:/>|>.*?</t2pw:entity>)', "", cut, count=1, flags=re.S)
    cut = re.sub(r' (?:source|target)Species="%s"' % re.escape(hid), "", cut)  # OQ-50: a link names the species it ends on
''')


go("tests/test_vision_checks.py", [tvc])
