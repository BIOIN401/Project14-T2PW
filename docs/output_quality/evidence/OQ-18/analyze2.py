"""OQ-18: the PROPOSED agreement rule, evaluated offline on collect.json + chebi_cache.json (no network, no DB)."""
import sys, json, re, html, collections
sys.path.insert(0, "C:/t/oq/OQ-18/src")
from t2pw.mapping.compound_confirm import name_forms, name_variants, _forms_match, split_synonyms

D = "C:/t/vis-runs/scratch/oq/OQ-18/"
rows = json.load(open(D + "collect.json", encoding="utf-8"))
cache = json.load(open(D + "chebi_cache.json", encoding="utf-8"))

TAGS = re.compile(r"<[^>]+>")
CHARGE = re.compile(r"\(\d*[+\-\u2212]\)$")
STEREO = re.compile(r"^(\(\s*\d*[RSEZrsez][\d,RSEZrsez\s]*\)-?)+")


def clean(s):
    s = TAGS.sub("", html.unescape(str(s or ""))).strip()
    s = CHARGE.sub("", s).strip()
    return s


def forms(names):
    out = set()
    for n in names:
        for v in name_variants(clean(n)):
            out |= set(name_forms(v))
            out |= set(name_forms(STEREO.sub("", v)))
    return out


def atoms(f, noH=False):
    f = re.sub(r"[+\-\u2212]\d*$", "", str(f or "").replace(" ", ""))
    c = {}
    for el, n in re.findall(r"([A-Z][a-z]?)(\d*)", f):
        if noH and el == "H":
            continue
        c[el] = c.get(el, 0) + int(n or 1)
    return c


def num(v):
    m = re.search(r"(\d+)", str(v or ""))
    return m.group(1) if m else None


out = collections.Counter()
detail = []
for r in rows:
    for n in sorted({v for v in r["chebi"].values() if v}):
        c = cache.get(n) or {"status": "unreachable"}
        if c["status"] == "not_found":
            v, why = "invalid", "not in ChEBI (404)"
        elif c["status"] != "ok":
            v, why = "unreachable", ""
        else:
            i = c["info"]
            theirs = forms([i.get("name"), i.get("ascii_name")] + list(i.get("synonyms") or []))
            paper = _forms_match(sorted(forms(r["strict"])), theirs)
            anyn = _forms_match(sorted(forms(r["names"])), theirs)
            f_ok = bool(r["formula"] and i.get("formula") and atoms(r["formula"], True) == atoms(i["formula"], True))
            kx = r["kegg_xref_chebi"]
            kx_ok = bool(kx and kx == n)
            kx_bad = bool(kx and kx != n)
            if paper:
                v, why = "keep", "paper-name"
            elif anyn or f_ok or kx_ok:
                v, why = "keep_flag", "only record-consistent: " + ",".join(x for x, ok in (("db-name", anyn), ("formula", f_ok), ("kegg-xref", kx_ok)) if ok)
            else:
                v, why = "drop", "no name, formula or KEGG cross-reference agrees" + ("; KEGG says CHEBI:%s" % kx if kx_bad else "")
            if kx_bad and v != "drop":
                why += " | KEGG xref differs: %s" % kx
        if r["strict"][0] in ("MK", "fatty acid", "APC", "2,3-diacylglucosamine"):
            print("DEBUG", r["strict"], n, v, why, sorted(forms(r["strict"]))[:6], sorted(theirs & set(forms(r["strict"])))[:6] if c["status"] == "ok" else "")
        out[v] += 1
        if v != "keep":
            detail.append((r["run"], r["strict"][0], n, v, why, (c.get("info") or {}).get("name")))
print(dict(out), "of", sum(out.values()), "id instances in", len(rows), "rows;", len({(d[0], d[1], d[2]) for d in detail}), "non-keep")
for d in detail:
    print(" | ".join(str(x)[:70] for x in d))
