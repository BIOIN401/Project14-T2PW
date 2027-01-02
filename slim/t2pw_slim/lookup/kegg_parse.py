"""KEGG flat-file and equation parsing (moved out of kegg.py to keep that file under 400 lines)."""
from __future__ import annotations

import re
from typing import Any, Optional
from urllib.parse import quote

BASE = "https://rest.kegg.jp/"
BATCH = 10      # entries per get/link call
KEEP = {"ENTRY", "NAME", "EQUATION", "ENZYME", "REACTION", "ORTHOLOGY", "RCLASS", "COMMENT", "ALL_REAC"}  # a module also lists 7000 organisms: skipped
CID = re.compile(r"[CG]\d{5}")


ODD = re.compile(r"[^A-Za-z0-9 .\-_()\[\]';]+")  # job 51: KEGG's find answers HTTP 400 to a comma, colon, slash, = & # % * < ! @ ~ ^ | \\ $ { } any non-ASCII letter (tested live), and see _q


def _q(s: str) -> str:
    """A find/ query: every character KEGG refuses becomes a space, so "1,2-diacylglycerol" asks for "1 2-diacylglycerol".
    Only the query changes; callers still compare the hits with the original name."""
    s = re.sub(r"\s+\)", ")", re.sub(r"\(\s+", "(", ODD.sub(" ", s)))  # "(2 )" is a 400 as well
    words = (w.lstrip("-") for w in s.split())  # a word that starts with "-" or holds no letter or digit is a 400 too ("a -b", "a )")
    return quote(" ".join(w for w in words if any(c.isalnum() for c in w))).replace("%20", "+")


BATCH_URL = re.compile(re.escape(BASE) + r"(get|link/[a-z]+)/([A-Za-z0-9.:+\-]+)$")


def batch(url: str) -> Optional[tuple[str, list[str]]]:
    """(the operation, the asked ids) of a get/ or link/ url whose answer can be cut up by id, else None."""
    m = BATCH_URL.match(url)
    if not m:
        return None
    ids = ["md:" + x if m[1] == "get" and re.fullmatch(r"M\d{5}", x) else x for x in m[2].split("+")]
    return (m[1], ids) if all(":" in x for x in ids) else None


def by_id(op: str, ids: list[str], text: Optional[str]) -> Optional[dict[str, str]]:
    """{asked id: its part of the answer, "" when KEGG answered nothing for it}; None if a line or entry fits no asked id."""
    got = dict.fromkeys(ids, "")
    if op == "get":
        bare = {x.split(":", 1)[1]: x for x in ids}
        for blob in re.split(r"(?m)^///[ \t]*\r?\n?", text or ""):
            if not blob.strip():
                continue
            m = re.match(r"\s*ENTRY +(?:EC )?(\S+)", blob)  # KEGG puts a blank line between entries
            if not (m and m[1] in bare):
                return None
            got[bare[m[1]]] = blob + "///\n"  # an id asked twice is answered twice: keep one
    else:
        for line in (text or "").splitlines():
            first, tab, _ = line.partition("\t")
            if line and not (tab and first in got):
                return None
            if line:
                got[first] += line + "\n"
    return got


def _get(f: Any, path: str) -> str:
    return f.get_text(BASE + path) or ""


def search(f: Any, db: str, t: str) -> list[list[str]]:
    """The [id, name] rows of find/<db>/<t>."""
    q = _q(re.sub(r"^(l|d|dl)-", "", t, flags=re.I))  # job 25: KEGG find has no hit for "d-galactose", only "galactose"
    return [ln.split("\t") for ln in _get(f, f"find/{db}/{q}").splitlines() if "\t" in ln]


def parse_flat(text: str) -> list[dict[str, list[str]]]:
    """KEGG flat files (entries end with ///) -> one {KEY: [lines]} per entry, only the keys in KEEP."""
    out = []
    for blob in text.split("\n///"):
        d: dict[str, list[str]] = {}
        key = ""
        for line in blob.splitlines():
            if line.strip() and line[0] != " ":
                key, _, rest = line.partition(" ")
                if key in KEEP:
                    d.setdefault(key, []).append(rest.strip())
            elif line.strip() and key in KEEP:
                d[key].append(line.strip())
        if "NAME" in d:  # job 67: a one-letter name is a symbol ("A" is Acceptor, and ChEBI's code for L-alanine), unless it is all there is
            d["NAME"] = [n for n in d["NAME"] if len(n.rstrip(";").strip()) > 1] or d["NAME"]
        if d:
            out.append(d)
    return out


def entries(f: Any, prefix: str, ids: list[str]) -> dict[str, dict[str, list[str]]]:
    """get/<prefix>:<id>+... in batches of 10: {id: entry}."""
    out: dict[str, dict[str, list[str]]] = {}
    for i in range(0, len(ids), BATCH):
        for e in parse_flat(_get(f, "get/" + "+".join(f"{prefix}:{x}" for x in ids[i:i + BATCH]))):
            out[e["ENTRY"][0].split()[0]] = e
    return out


def parse_module(text: str) -> tuple[list[tuple[list[str], list[str], list[str]]], dict[str, str]]:
    """([(reaction ids, from compounds, to compounds)] in route order, {reaction id: enzyme name})."""
    es = parse_flat(text)
    e = es[0] if es else {}
    route = []
    for line in e.get("REACTION", []):
        m = re.match(r"(R\d{5}(?:[,+]R\d{5})*)\s+(.*?)\s*->\s*(.*)$", line)
        # job 449: "," joins alternatives, "+" reactions that run together ("R02289+R08433,R10243"): a step is read from its single
        # reactions; a line of "+" groups only is left out, as the frame reads several reactions as alternatives, not as a chain
        if m and (one := [a for a in m[1].split(",") if "+" not in a]):
            route.append((one, CID.findall(m[2]), CID.findall(m[3])))
    named = []
    for line in e.get("ORTHOLOGY", []):
        m = re.match(r"\S+\s+(.+?)\s*(?:\[EC:[^\]]*\])?\s*\[RN:([^\]]*)\]", line)
        if m:
            named.append((m[1], m[2].split()))
    enz: dict[str, str] = {}
    for name, rns in named:
        for rn in rns:
            enz.setdefault(rn, name)
    return route, enz


def equation(eq: str) -> tuple[list[tuple[str, Optional[float]]], list[tuple[str, Optional[float]]]]:
    def side(s: str) -> list[tuple[str, Optional[float]]]:
        out = []
        for t in s.split(" + "):
            m = re.search(r"(?:(\d+)\s+)?\b([CG]\d{5})", t)
            if m:
                out.append((m[2], float(m[1]) if m[1] else None))
        return out
    left, _, right = eq.partition("<=>")
    return side(left), side(right)


def kos(f: Any, rids: list[str]) -> dict[str, list[str]]:
    """{reaction: its KOs} (link/ko in batches)."""
    out: dict[str, list[str]] = {}
    for i in range(0, len(rids), BATCH):
        for ln in _get(f, "link/ko/" + "+".join("rn:" + x for x in rids[i:i + BATCH])).splitlines():
            a, _, b = ln.partition("\t")
            if b:
                out.setdefault(a.removeprefix("rn:"), []).append(b.removeprefix("ko:"))
    return out


def ko_genes(f: Any, code: str, rids: list[str]) -> tuple[dict[str, list[str]], dict[str, list[str]]]:
    """({reaction: its KOs}, {KO: the organism's genes for it}): the ortholog test of ``kegg_cpd.ortho_steps``, per reaction. It stands in
    for the EC check where the EC is partial or missing (R08754 EC 1.3.1.-, K10960 has an Arabidopsis gene)."""
    ko = kos(f, rids)
    ks = sorted({k for v in ko.values() for k in v})
    has: dict[str, list[str]] = {}
    for i in range(0, len(ks), BATCH):
        for ln in _get(f, f"link/{code}/" + "+".join("ko:" + k for k in ks[i:i + BATCH])).splitlines():
            a, _, b = ln.partition("\t")
            if b:
                has.setdefault(a.removeprefix("ko:"), []).append(b.split(":", 1)[-1])
    return ko, has
