"""KEGG bulk tables + compound-name matching + a step matcher."""
import collections, gzip, json, re, sys
from fx import F, S
sys.path.insert(0, str(S / "wt/slim/tests/set"))
import score as SC
f = F()
def tab(p): return [ln.split("\t") for ln in (f.get_text("https://rest.kegg.jp/" + p) or "").splitlines() if "\t" in ln]
GR = SC.GREEK
def nn(s):
    s = re.sub(r"</?[a-z]+>", "", s.lower().strip())
    for g, w in GR.items(): s = s.replace(g, w)
    s = re.sub(r"ic acid\b", "ate", s); s = s.replace("diphosphate", "bisphosphate") if "1,6-" in s or "1,3-" in s else s
    s = s.replace("biphosphate", "bisphosphate").replace("pyrophosphate","diphosphate")
    s = re.sub(r"\b(alpha|beta|a|b)-?(?=(d|l)-)", "", s)
    s = re.sub(r"\b[dl]-", "", s)
    return re.sub(r"[^a-z0-9+]", "", s)
CN, first = {}, {}
name2c = collections.defaultdict(set)
for c, ns in tab("list/compound") + tab("list/glycan"):
    L = [x.strip() for x in ns.split("; ")]; CN[c] = L
    for x in L:
        first.setdefault(x, c)
        if len(x) > 1: name2c[nn(x)].add(c)
pb = json.load(gzip.open(S / "wt/data/pathbank_compound_names.json.gz"))["names"]
pbk = lambda s: re.sub(r"[^a-z0-9]", "", re.sub(r"</?[a-z]+>", "", s.lower().translate(str.maketrans({"α":"a","β":"b","γ":"g","δ":"d","ω":"w"}))))
k2c = collections.defaultdict(set)
for c, L in CN.items():
    if c[0] == "C":
        for x in L:
            if len(x) > 3: k2c[pbk(x)].add(c)
n2pw = collections.defaultdict(set)
for i, L in pb.items():
    for x in L: n2pw[x.split("|", 1)[1]].add(i)
CUR_C = {"C00001","C00002","C00008","C00020","C00003","C00004","C00005","C00006","C00007","C00009","C00010","C00011","C00013","C00014","C00080","C00288","C00536",
 "C00019","C00021","C00053","C00054","C00015","C00016","C01352","C00063","C00055","C00399","C00390","C00061","C01847","C00138","C00139","C00035","C00044","C00028","C00030","C00027","C00472","C00530","C00342","C00343","C04253","C04570","C01342","C00131","C15602","C15603"}
def cids(name):
    """KEGG ids of a compound name: KEGG's names, then PathBank's synonyms of the same compound."""
    out = set(name2c.get(nn(name), ())) | set(k2c.get(pbk(name), ()))
    if not out:
        for i in n2pw.get(pbk(name), ()):
            for x in pb[i]: out |= k2c.get(x.split("|", 1)[1], set())
    return {c for c in out if c[0] == "C"} or out
def side(s):
    out = []
    for t in s.split(" + "):
        t = t.strip()
        c = first.get(t)
        if not c:
            t2 = re.sub(r"^(\d+|n|\(n[+-]\d+\)|m|2n)\s+", "", t); t2 = re.sub(r"\((n|m|n[+-]1|m[+-]n|side \d)\)$", "", t2); c = first.get(t2)
        out.append(c or "?" + t)
    return out
RX, RN = {}, {}
for r, s in tab("list/reaction"):
    p = s.split("; "); eq = next((x for x in reversed(p) if "<=>" in x), "")
    i = s.find(eq); a, _, b = eq.partition(" <=> ")
    RX[r] = (side(a), side(b)); RN[r] = eq
rn_ko, rn_ec, rn_map, rn_mod, map_rn, mod_rn = (collections.defaultdict(set) for _ in range(6))
for a, b in tab("link/ko/reaction"): rn_ko[a[3:]].add(b[3:])
for a, b in tab("link/reaction/enzyme"): rn_ec[b[3:]].add(a[3:])
for a, b in tab("link/reaction/pathway"):
    if a.startswith("path:map"): rn_map[b[3:]].add(a[5:]); map_rn[a[5:]].add(b[3:])
for a, b in tab("link/reaction/module"): rn_mod[b[3:]].add(a[3:]); mod_rn[a[3:]].add(b[3:])
MAPS, MODS = dict(tab("list/pathway")), dict(tab("list/module"))
OK, OE = {}, {}
for o in ("hsa", "eco", "sce", "ath"):
    OK[o] = {a[3:] for a, _ in tab(f"link/{o}/ko")}; OE[o] = {a[3:] for a, _ in tab(f"link/{o}/enzyme")}
CODE = {"Homo sapiens": "hsa", "Escherichia coli": "eco", "Saccharomyces cerevisiae": "sce", "Arabidopsis thaliana": "ath"}
def gene(r, o):
    """The organism has a gene for the reaction: by ortholog when KEGG lists any, else by EC."""
    return bool(rn_ko[r] & OK[o]) if rn_ko[r] else bool(rn_ec[r] & OE[o])
def main(cs):
    m = {c for c in cs if c not in CUR_C}
    return m or set(cs)
byc = collections.defaultdict(set)
for r, (a, b) in RX.items():
    for c in set(a) | set(b): byc[c].add(r)
def gside(txt):
    names = [x.strip() for x in txt.split(" + ")]
    m = [n for n in names if n.lower() not in SC.CURRENCY and n.lower() not in ("hydrogen","pppi","triphosphate","oxidized electron acceptor","reduced acceptor","electron-transfer flavoprotein","reduced electron-transfer flavoprotein")]
    return m or names
def hits(gold):
    """[(reaction, reversed?)] for a gold step 'A + B => C + D' by the scorer's rule (one main in, one main out)."""
    a, b = gold.split(" => "); A = set().union(*(cids(x) for x in gside(a))); B = set().union(*(cids(x) for x in gside(b)))
    out = []
    for r in set().union(*(byc[c] for c in A)) if A and B else ():
        l, rr = RX[r]; ml, mr = main(l), main(rr)
        if A & ml and B & mr: out.append((r, False))
        elif A & mr and B & ml: out.append((r, True))
    return sorted(out), A, B
# class and stereo names of the gold list -> the KEGG record that stands for them (hand-made; used only to JUDGE, never by an option)
ALIAS = {"LysoPA(":"C00681 C03849","PA(":"C00416","CDP-DG(":"C00269","DG(":"C00641 C00165","PC(":"C00157","LysoPC(":"C04230","PE(":"C00350","LysoPE(":"C04438",
 "PS(":"C02737","PGP(":"C03892","PG(":"C00344","CL(":"C05980","Glycerol 3-phosphate":"C00093","3-Hydroxydodecanoyl-CoA":"C05262","3-Hydroxydecanoyl-CoA":"C05264",
 "3-hydroxyoctanoyl-CoA":"C05266","3-Hydroxyhexanoyl-CoA":"C05268","3-Hydroxybutyryl-CoA":"C01144","Uridine diphosphate glucuronic acid":"C00167","Caproic acid":"C01585",
 "an L-1-phosphatidylglycerol-phosphate":"C03892","an L-1-phosphatidyl-glycerol":"C00344","a CDP-diacylglycerol":"C00269","a Cardiolipin":"C05980",
 "1-Acyl-sn-glycerol 3-phosphate":"C00681","1,2-Diacyl-sn-glycerol 3-phosphate":"C00416","Peroxyaminoacrylate":"C20249","Ureidoacrylate peracid":"C20231",
 "3-Aminoacrylate":"C20253 C02218","2-Aminoacrylic acid":"C02218 C20253","Hydroxypropionic acid":"C01013","Phosphatidyl-ethanolamide":"C00350","Phosphatidyl-N-methylethanolamine":"C01241",
 "β-D-fructofuranose 6-phosphate":"C00085 C05345","Fructose 6-phosphate":"C00085 C05345","Cobalamin":"C00853 C05776","coenzyme B12":"C00194","β-D-Glucose 6-phosphate":"C01172 C00092",
 "Glucose 6-phosphate":"C00092 C00668 C01172","D-glucosamine 6-phosphate":"C00352","Glucosamine 6-phosphate":"C00352","Glucosamine-1P":"C06156","Selenodiglutathione":"C18870",
 "α-D-Glucose":"C00031 C00267","diphosphate":"C00013","Quinone":"C15602","Long-chain fatty acyl-CoA":"C00040 C02843","Palmitoyl-CoA":"C00154 C00040"}
_c = cids
def cids(name):
    for k, v in ALIAS.items():
        if name == k or (k.endswith("(") and name.startswith(k)): return set(v.split()) | (_c(name) if not k.endswith("(") else set())
    return _c(name)
# Rhea's names -> KEGG record. Judging only (the pipeline has ChEBI ids for this; ChEBI is not reachable here).
RHEA = {"1,2-diacyl-sn-glycero-3-phosphate":"C00416","1-acyl-sn-glycero-3-phosphate":"C00681","2-acyl-sn-glycero-3-phosphate":"C03974","1,2-diacyl-sn-glycero-3-phosphocholine":"C00157",
"1-acyl-sn-glycero-3-phosphocholine":"C04230","1,2-diacyl-sn-glycero-3-phosphoethanolamine":"C00350","1-acyl-sn-glycero-3-phosphoethanolamine":"C04438","1,2-diacyl-sn-glycero-3-phospho-L-serine":"C02737",
"CDP-1,2-diacyl-sn-glycerol":"C00269","1,2-diacyl-sn-glycero-3-phospho-(1'-sn-glycero-3'-phosphate)":"C03892","1,2-diacyl-sn-glycero-3-phospho-(1'-sn-glycerol)":"C00344","cardiolipin":"C05980",
"1,2-diacyl-sn-glycerol":"C00641","sn-glycerol 3-phosphate":"C00093","dihydroxyacetone phosphate":"C00111","acyl-CoA":"C00040","fatty acyl-CoA":"C00040","triacyl-sn-glycerol":"C00422",
"3-deoxy-alpha-D-manno-2-octulosonate-8-phosphate":"C04478","3-deoxy-alpha-D-manno-oct-2-ulosonate":"C01187","CMP-3-deoxy-beta-D-manno-octulosonate":"C04121",
"N-acyl-D-glucosamine 6-phosphate":"C00357","N-acyl-D-mannosamine 6-phosphate":"C04257","aldehydo-N-acetyl-D-mannosamine":"C00645","aldehydo-N-acetyl-D-mannosamine 6-phosphate":"C04257",
"dTTP":"C00459","alpha-D-glucose 1-phosphate":"C00103","dTDP-alpha-D-glucose":"C00842","dTDP-4-dehydro-6-deoxy-alpha-D-glucose":"C11907","dTDP-4-dehydro-beta-L-rhamnose":"C00688","dTDP-beta-L-rhamnose":"C03319",
"beta-nicotinamide D-ribonucleotide":"C00455","(2Z,4Z)-2-amino-3-carboxymuconate 6-semialdehyde":"C04409","3-hydroxyanthranilate":"C00632","nicotinate beta-D-ribonucleotide":"C01185",
"UDP-alpha-D-galactose":"C00052","UDP-alpha-D-galactofuranose":"C03733","aldehydo-D-ribulose 5-phosphate":"C00199","D-ribulose 5-phosphate":"C00199","aldehydo-D-arabinose 5-phosphate":"C01112","D-arabinose 5-phosphate":"C01112",
"aldehydo-D-ribose 5-phosphate":"C00117","beta-D-fructose 6-phosphate":"C05345 C00085","D-glucosamine 6-phosphate":"C00352","alpha-D-glucosamine 6-phosphate":"C00352","alpha-D-glucosamine 1-phosphate":"C06156",
"N-acetyl-alpha-D-glucosamine 1-phosphate":"C04501","UDP-N-acetyl-alpha-D-glucosamine":"C00043","N-acetyl-D-glucosamine 6-phosphate":"C00357","quinone":"C15602","quinol":"C15603",
"(S)-3-hydroxyacyl-CoA":"C01144","beta-D-fructose 1,6-bisphosphate":"C05378 C00354","(2R)-3-phospho-glyceroyl phosphate":"C00236","(2R)-3-phosphoglycerate":"C00197","(2R)-2-phosphoglycerate":"C00631","(R)-glycerate":"C00258",
"(R)-lactate":"C00256","(S)-lactate":"C00186","glycine betaine":"C00719","an aldehyde":"C00071","aldehyde":"C00071","acetaldehyde":"C00084","acetate":"C00033","(S)-lactaldehyde":"C00424","(S)-propane-1,2-diol":"C02917","3-hydroxypropanoate":"C01013",
"alpha-D-xylulose 5-phosphate":"C00231","D-xylulose 5-phosphate":"C00231","glyoxylate":"C00048","allantoate":"C00499","(S)-allantoin":"C02350"}
_c2 = cids
def cids(name):
    b = re.sub(r"^(an?|n) ", "", name); b = re.sub(r"\((in|out)\)$", "", b)
    return set(RHEA[b].split()) if b in RHEA else (_c2(name) or _c2(b) or _c2(re.sub(r"\b(alpha|beta|aldehydo|all-trans)-", "", b)))
import functools
cids = functools.lru_cache(None)(cids)
