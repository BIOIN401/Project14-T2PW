"""VIS-13 review round 1: candidate mechanisms for short-name-only PathBank matches, measured on
(1) the audit-wrong records of the corpus + showcases (real IR records), (2) the reviewer's correct list,
(3) a systematic abbreviation probe, (4) every curated PathBank compound whose short name is not its synonym.
Probe shapes: 'single' = the record holds only P as candidate (reviewer's shape); 'tie' = the record holds every row
sharing that short name (an ambiguous exact-name match). usage: evalmech.py DATA.json OUT.json"""
import json, re, sys, collections, glob
sys.path.insert(0, "C:/t/vis13/src")
from t2pw.pwml.writer import _greek_spelled, _LEADING_DESCRIPTORS
k = lambda s: re.sub(r"[\W_]+", "", str(s or "").casefold())
D = json.load(open(sys.argv[1])); NS, CUR = set(D["not_synonym"]), set(D["curated"])
OWN, SHR = set(D["owned"]), set(D["shared"]); CON = OWN | SHR
rows = json.load(open("C:/t/vis13-work/r1/all_compounds.json", encoding="utf-8")); by = {int(r["id"]): r for r in rows}
short_ix = collections.defaultdict(set)
for r in rows:
    if k(r["short_name"]): short_ix[k(r["short_name"])].add(int(r["id"]))

def greek_only(name, short):  # matches the short name only after dropping a Greek letter
    plain = {k(name), k(_LEADING_DESCRIPTORS.sub("", re.sub(r"^\s*(\([^)]*\)|[LD]|\d+'*)-", "", name)))}
    return k(short) not in plain and k(_LEADING_DESCRIPTORS.sub("", _greek_spelled(name))) == k(short)

MECH = {
    "M0 current (refuse every not_synonym)": lambda n, p, tie: p in NS,
    "Mb curated exemption only": lambda n, p, tie: p in NS and p not in CUR,
    "Mc1 contested only": lambda n, p, tie: p in NS and p in CON,
    "Mc2 contested + greek-fragment": lambda n, p, tie: p in NS and (p in CON or greek_only(n, by[p]["short_name"])),
    "Mc3 contested + greek + record tie (not curated)": lambda n, p, tie: p in NS and (p in CON or greek_only(n, by[p]["short_name"]) or (tie and p not in CUR)),
    "Mc4 contested + greek + record tie": lambda n, p, tie: p in NS and (p in CON or greek_only(n, by[p]["short_name"]) or tie),
    "Mg owned + greek + (shared and record tie), curated exempt": lambda n, p, tie: p in NS and p not in CUR and (p in OWN or greek_only(n, by[p]["short_name"]) or (p in SHR and tie)),
    "Mf contested + greek, curated exempt": lambda n, p, tie: p in NS and p not in CUR and (p in CON or greek_only(n, by[p]["short_name"])),
}
WRONG = [("MK", 15980, True), ("MK", 15980, True), ("Mg2", 58034, False), ("Mg2", 58034, False), ("UMP", 41234, False),
         ("SAM", 14804, False), ("SAM", 14804, False), ("Pi", 629, False), ("α-KG", 6344, False), ("CDG", 15706, True)]
REVIEWER = [("Gln", 500), ("Pro", 106), ("Man", 111), ("S1P", 188), ("aKG", 134), ("ACP", 104621), ("Arg", 281137),
            ("Orn", 108676), ("cAMP", 284410), ("CoA", 112813), ("CoA", 112818), ("PRPP", 108758)]
EXTRA_RIGHT = {("H+", 109267)}
DOUBT = {("S1P", 40443), ("S1P", 40444)}
ABBR = ("ATP ADP AMP GTP GDP GMP CTP CDP CMP UTP UDP UMP dATP dTTP dCTP dGTP NAD NAD+ NADH NADP NADP+ NADPH FAD FADH2 FMN "
        "CoA AcCoA Pi PPi SAM SAH PEP DHAP G3P GAP G6P F6P FBP F16BP R5P Ru5P E4P S7P 2PG 3PG OAA aKG KG cAMP cGMP GSH GSSG "
        "THF DHF PLP TPP ThDP ACP CO2 H2O NH3 H2O2 IMP XMP PRPP IPP DMAPP GPP FPP GGPP MEP DXP UQ MK PQ Glc Gal Fru Man Rib "
        "Xyl Ara Fuc Rha GlcNAc GalNAc ManNAc Neu5Ac GlcA GalA Kdo Hep UDP-Glc UDP-GlcNAc Ala Arg Asn Asp Cys Gln Glu Gly His "
        "Ile Leu Lys Met Phe Pro Ser Thr Trp Tyr Val Orn Cit GABA DOPA 5-HT ALA PBG O2 H+ Na+ K+ Ca2+ HCO3- LPS PG PE PC PS "
        "PI DAG TAG CDP-DAG PA LPA Cer S1P SM").split()
RIGHT_IN_PROBE = set(REVIEWER) | EXTRA_RIGHT

def tie_of(a, p):  # the record holds another candidate with that short name (an ambiguous exact-name match)
    return len({i for i in short_ix.get(k(a), ()) if i != p}) > 0

out = {}
for name, f in MECH.items():
    r = {"wrong_refused": sum(1 for a, p, t in WRONG if f(a, p, t)), "wrong_total": len(WRONG)}
    for shape in ("single", "tie"):
        lost = [(a, p) for a, p in REVIEWER if f(a, p, shape == "tie" and tie_of(a, p))]
        r["reviewer_lost_" + shape] = lost
    probe = [(a, p) for a in ABBR for p in short_ix.get(k(a), ()) if p in NS]
    pr, pw = collections.Counter(), collections.Counter()
    for shape in ("single", "tie"):
        for a, p in probe:
            v = "right" if (a, p) in RIGHT_IN_PROBE or (p in CUR and (a, p) not in DOUBT) else "doubtful" if (a, p) in DOUBT else "wrong"
            if f(a, p, shape == "tie" and tie_of(a, p)):
                pr[(shape, v)] += 1
            pw[(shape, v)] += 1
    r["probe_refused"] = {"%s/%s" % kk: n for kk, n in sorted(pr.items())}
    r["probe_total"] = {"%s/%s" % kk: n for kk, n in sorted(pw.items())}
    cur_cases = [(by[p]["short_name"], p) for p in CUR if p in NS]
    r["curated_lost_single"] = sum(1 for a, p in cur_cases if f(a, p, False))
    r["curated_lost_tie"] = sum(1 for a, p in cur_cases if f(a, p, tie_of(a, p)))
    r["curated_cases"] = len(cur_cases)
    r["probe_right_lost_list"] = sorted({(a, p, by[p]["name"][:30]) for a, p in probe if ((a, p) in RIGHT_IN_PROBE or p in CUR) and f(a, p, False)})[:20]
    r["curated_lost_examples"] = sorted((a, p, by[p]["name"][:30]) for a, p in cur_cases if f(a, p, False))[:15]
    out[name] = r
    print("==", name); [print("  ", kk, v) for kk, v in r.items()]
json.dump(out, open(sys.argv[2], "w", encoding="utf-8"), indent=1, ensure_ascii=False)
