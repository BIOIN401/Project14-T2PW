"""Sort the gold steps a run missed by cause. No LLM calls; KEGG goes through the cached fetcher.

    python tests/set/misses.py RUNLIST [--csv out.csv] [--md out.md]     (--selftest runs a few asserts)

RUNLIST is the stdout of checks_live/pathways.py (lines ``<key> ... run=<folder>``; the last line of a key wins). "Missed"
is score.match() (exact, loose and chain finds all count as found); gold_side and run_steps give the keys the
tiers below compare. Each missed step gets ONE label, the first that holds:

  scorer_miss   a stated/filled run step has this chemistry but score.py does not count it: names agree once stereo
                prefixes, charge, "-ate"/"-ic acid" and Greek letters are ignored, or when the step's currency
                molecules are kept, or the step runs the other way and is reversible.
  id_mismatch   a run step has the chemistry under other names: a KEGG synonym of a gold compound, or a name that
                differs only by an alpha/beta anomer mark (beta-D-galactose vs D-galactose).
  finer_split   one run step stands for the shortest chain of 2-3 gold steps that includes the missed one.
  db_not_pulled KEGG has a reaction joining a gold input and a gold output (gold ids mapped to KEGG, else looked up by
                name; currency ids dropped) that the run does not cite, and the organism has a gene for its EC.
  not_in_text   no main compound (gold names + KEGG synonyms) occurs in papers/*.txt (agent.jsonl keeps only queries
                and ids, not the tool replies, so it is not searched; by-name runs have no papers).
  other         the rest, with a one-line reason.
A KEGG fetch error stops that row; it is reported as kegg_error and the exit code is 1.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
from collections import Counter
from pathlib import Path
from urllib.parse import quote

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))
from score import CURRENCY, CURRENCY_IDS, GREEK, gold_side, match, norm, run_steps  # noqa: E402
from t2pw_slim.lookup.http import FetchError  # noqa: E402

LABELS = ["scorer_miss", "id_mismatch", "finer_split", "db_not_pulled", "not_in_text", "other"]
KEGG = "https://rest.kegg.jp/"
CID, RID = re.compile(r"\bC\d{5}\b"), re.compile(r"\bR\d{5}\b")
# KEGG ids left out of the reaction-pair search (they sit in hundreds of reactions): carriers, water, O2, H2O2, H+, CO2, NH3, Pi, PPi, ATP/ADP/AMP, NAD(P)(H), CoA
SKIP_IDS = CURRENCY_IDS | {"C00001", "C00007", "C00027", "C00080", "C00011", "C00014", "C00009", "C00013", "C00002", "C00008",
                           "C00020", "C00003", "C00004", "C00005", "C00006", "C00010"}


def greek(name: str) -> str:
    s = (name or "").lower()
    for g, w in GREEK.items():
        s = s.replace(g, w)
    return s


def loose(name: str) -> str:
    """Name key that ignores what score.norm keeps: stereo/locant groups, charge, -ate/-ic acid, d-/l-/cis-/trans-."""
    s = greek(name)
    s = re.sub(r"[\(\[][\d,'+\-a-z ]{0,12}[\)\]]-?", " ", s) if len(s) > 8 else s
    s = re.sub(r"(?<![a-z])((di|tri|tetra)-?)?(all|cis|trans|dl|d|l|meso)-", "", s)
    s = re.sub(r"\s+acid\b", "", s)
    s = re.sub(r"(ic|ate|ium|ion)\b", "", s)
    return re.sub(r"[^a-z]+", "", s) + "".join(sorted(re.sub(r"\D", "", s)))  # locants in any order: 9,9',15 = 9,15,9'


def bare(name: str) -> str:
    """loose() without the anomer mark: beta-D-galactose and D-galactose agree (alpha-carotene and beta-carotene do not)."""
    return loose(re.sub(r"(alpha|beta)-[dl]-", "", greek(name)))


def is_cur(name: str) -> bool:
    return (name or "").lower().strip() in CURRENCY


def gold_main(names) -> list[str]:
    return [n for n in names if (n or "").strip() and not is_cur(n)] or [n for n in names if (n or "").strip()]


def run_view(pw: dict):
    """Per non-possible run reaction: dict(rid, rev, in/out main compounds, in/out all compounds), compound = (names, ids)."""
    comp = {}
    for c in pw.get("compounds", []):
        names = {c.get("name", "")} | (set() if c.get("is_class") else set(c.get("synonyms", [])))
        ids = {str(c[f]).upper() for f in ("chebi", "kegg", "pathbank") if c.get(f)}
        comp[c["id"]] = ((names, ids), is_cur(c.get("name", "")) or bool(ids & CURRENCY_IDS))
    empty = ((set(), set()), False)
    out = []
    for r in pw.get("reactions", []):
        if r.get("status") == "possible":
            continue
        d = {"rid": r["id"], "rev": bool(r.get("reversible"))}
        for k in ("inputs", "outputs"):
            parts = [comp.get(p["ref"], empty) for p in r.get(k, [])]
            allp = [x for x, _ in parts]
            d[k], d[k + "_all"] = [x for x, cur in parts if not cur] or allp, allp
        out.append(d)
    return out


def field(t: str, key: str) -> str:
    """One KEGG flat-file field with its continuation lines, joined by spaces."""
    m = re.search(rf"^{key}\s+(.*?)(?=^\S|\Z)", t, re.M | re.S)
    return re.sub(r"\s+", " ", m.group(1)).strip() if m else ""


class Kegg:
    _chebi: dict | None = None  # ChEBI -> KEGG compound, parsed once for all rows

    def __init__(self, f, organism: str):
        self.f, self.organism = f, organism
        self._cpd, self._rn, self._org = {}, {}, "?"

    def text(self, path: str) -> str:
        return self.f.get_text(KEGG + path) or ""  # a FetchError propagates; main() reports the row as kegg_error

    def chebi_to_c(self, chebi: str):
        if Kegg._chebi is None:
            Kegg._chebi = {}
            for line in self.text("conv/chebi/compound").splitlines():
                a, _, b = line.partition("\t")  # "cpd:C00001\tchebi:15377" or the other way round
                if a.startswith("cpd:"):
                    a, b = b, a
                Kegg._chebi.setdefault("CHEBI:" + a[6:], b[4:])
        return Kegg._chebi.get(chebi.upper())

    def c_ids(self, ids) -> list[str]:
        out = []
        for x in ids:
            x = str(x).upper()
            c = x if CID.fullmatch(x) else self.chebi_to_c(x) if x.startswith("CHEBI:") else None
            if c and c not in out:
                out.append(c)
        return out

    def by_name(self, name: str) -> list[str]:
        """KEGG compound whose name list has this exact name (for gold ids with no KEGG mapping)."""
        try:
            lines = self.text("find/compound/" + quote(name).replace("%20", "+")).splitlines()
        except FetchError as e:
            if e.status == 400:  # KEGG refuses some names (brackets, stereo prefixes); that is no outage
                return []
            raise
        for line in lines:
            cid, _, names = line.partition("\t")
            if name.lower() in [n.strip().lower() for n in names.split(";")]:
                return [cid.split(":")[-1]]
        return []

    def names(self, cs: list[str]) -> list[str]:
        """All KEGG names of these compounds."""
        need = [c for c in cs if c not in self._cpd]
        for i in range(0, len(need), 10):
            for blob in self.text("get/" + "+".join(need[i:i + 10])).split("\n///"):
                m = re.search(r"^ENTRY\s+(C\d{5})", blob, re.M)
                if m:
                    self._cpd[m.group(1)] = [n.strip() for n in field(blob, "NAME").split(";") if n.strip()]
        return [n for c in cs for n in self._cpd.get(c, [])]

    def reactions_of(self, c: str) -> set[str]:
        return {l.split("\t")[1][3:] for l in self.text("link/reaction/" + c).splitlines() if "\t" in l}

    def reaction(self, rid: str) -> dict:
        if rid not in self._rn:
            t = self.text("get/" + rid)
            left, _, right = field(t, "EQUATION").partition("<=>")
            ecs = [e for e in field(t, "ENZYME").split() if "-" not in e]  # 2.1.1.- is no EC: treated as no EC
            self._rn[rid] = {"left": set(CID.findall(left)), "right": set(CID.findall(right)), "ecs": ecs}
        return self._rn[rid]

    def organism_has(self, ecs: list[str]) -> bool:
        if not ecs:
            return True
        if self._org == "?":
            self._org = None
            for line in self.text("find/genome/" + self.organism.replace(" ", "+")).splitlines():
                code, _, nm = line.partition("\t")[2].partition("; ")
                if code and nm.split(" (")[0].casefold() == self.organism.casefold():
                    self._org = code
                    break
        if self._org is None:
            return True  # ponytail: unknown organism code -> do not rule the reaction out
        return bool(self.text(f"link/{self._org}/" + "+".join("ec:" + e for e in ecs[:10])).strip())


def side_tier(gnames, gkeys, gsyn, rside: list, rall: list) -> tuple[int, str]:
    """Best way a run side matches a gold side: 0 exact (score keys), 1 loose name / currency kept, 2 KEGG synonym,
    3 same name without the alpha/beta anomer mark, 9 none."""
    gl = {loose(n) for n in gnames} - {""}
    gs = {norm(n) for n in gsyn} | {loose(n) for n in gsyn}
    gb = {bare(n) for n in gnames} - {""}
    best = (9, "")
    for tier, comps in ((1, rside), (1.2, rall)):
        for names, ids in comps:
            keys = {norm(n) for n in names} | ids
            if keys & gkeys:
                return 0, ""
            if {loose(n) for n in names} & gl:
                best = min(best, (tier, "loose name" if tier == 1 else "currency kept"))
            elif ({norm(n) for n in names} | {loose(n) for n in names}) & gs:
                best = min(best, (2, "KEGG synonym"))
            elif {bare(n) for n in names} & gb and tier == 1:
                best = min(best, (3, "same name without the alpha/beta anomer mark"))
    return best


def spans(g: int, gsteps, rsteps, view):
    """Does one run step cover a short chain (2-3) of gold steps that includes missed gold step g? -> evidence or ''.
    Every main compound of the run step must be a compound of that chain (so sarcosine + THF -> glycine + CH2-THF,
    which only shares the ends with the folate chain, does not count)."""
    n = len(gsteps)
    keys = [(gold_side(s.get("inputs", []), s.get("input_chebi", [])), gold_side(s.get("outputs", []), s.get("output_chebi", [])))
            for s in gsteps]
    INF = 99
    D = [[INF] * n for _ in range(n)]  # D[a][b]: steps on the shortest chain a -> b, both counted (D[a][a] = 1)
    for a in range(n):
        D[a][a] = 1
    for _ in range(3):
        for a in range(n):
            for i in range(n):
                if D[a][i] < INF:
                    for j in range(n):
                        if i != j and keys[i][1] & keys[j][0] and D[a][i] + 1 < D[a][j]:
                            D[a][j] = D[a][i] + 1
    for k, (rin, rout) in enumerate(rsteps):
        if any(ki & rin and ko & rout for ki, ko in keys):
            continue  # this run step already is one gold step; it lumps nothing
        best = None  # the shortest chain this run step stands for
        for a in range(n):
            for b in range(n):
                L = D[a][b]
                if 2 <= L <= 3 and keys[a][0] & rin and keys[b][1] & rout and (best is None or L < best[0]):
                    chain = set().union(*(keys[x][0] | keys[x][1] for x in range(n) if D[a][x] + D[x][b] - 1 == L))
                    if all(({norm(m) for m in names} | ids) & chain for names, ids in view[k]["inputs"] + view[k]["outputs"]):
                        best = (L, a, b)
        if best and D[best[1]][g] + D[g][best[2]] - 1 == best[0]:
            return f"run step #{k} goes in one step from the input of gold step {best[1]} to the output of gold step {best[2]} ({best[0]} gold steps)"
    return ""


def accessions(pw: dict) -> dict:
    """KEGG reaction id -> 'r9 filled: a + b -> c' for every run reaction (any status) that cites it."""
    names = {c["id"]: c.get("name", "") for c in pw.get("compounds", [])}
    out = {}
    for r in pw.get("reactions", []):
        txt = " ".join(str(e.get(k) or "") for e in r.get("evidence", []) for k in ("accession", "note"))
        side = lambda k: " + ".join(names.get(p["ref"], "?") for p in r.get(k, []))  # noqa: E731
        for rid in RID.findall(txt):
            out.setdefault(rid, f"{r['id']} {r.get('status')}: {side('inputs')} -> {side('outputs')}")
    return out


def in_text(names, ntext: str, rtext: str) -> str:
    for n in names:
        k = norm(n)
        if len(k) >= 5 and k in ntext or (3 <= len(k) < 5 and re.search(r"(?<![a-z0-9])" + re.escape(n.lower()) + r"(?![a-z0-9])", rtext)):
            return n
    return ""


def classify_run(run: Path, gold: dict, kg: Kegg) -> list[tuple[str, str, str]]:
    pw = json.loads((run / "pathway.json").read_text(encoding="utf-8"))
    view, rsteps = run_view(pw), run_steps(pw)
    found_gi = match(pw, gold)[0]
    acc = accessions(pw)
    text = "\n".join(p.read_text(encoding="utf-8", errors="replace") for p in sorted((run / "papers").glob("*.txt")))
    ntext, rtext = norm(text), text.lower()
    gsteps = gold.get("steps", [])
    log = run / "agent.jsonl"  # the agent's tool calls (the tool replies are not kept)
    queried = [f"{d.get('tool')}:{(d.get('args') or {}).get('q', '')}" for d in map(json.loads, log.read_text(encoding="utf-8").splitlines())
               if d.get("tool") == "kegg"] if log.exists() else []
    out = []
    for gi, g in enumerate(gsteps):
        gin = gold_side(g.get("inputs", []), g.get("input_chebi", []))
        gout = gold_side(g.get("outputs", []), g.get("output_chebi", []))
        if gi in found_gi:
            continue  # found
        label = " + ".join(g.get("inputs", [])) + " -> " + " + ".join(g.get("outputs", []))
        ins, outs = gold_main(g.get("inputs", [])), gold_main(g.get("outputs", []))
        cin, cout = [[c for c in kg.c_ids(g.get(k, [])) if c not in SKIP_IDS] for k in ("input_chebi", "output_chebi")]
        cin = list(dict.fromkeys(cin + [c for n in ins[:3] for c in kg.by_name(n) if c not in SKIP_IDS]))  # gold ids with no KEGG id: by name too
        cout = list(dict.fromkeys(cout + [c for n in outs[:3] for c in kg.by_name(n) if c not in SKIP_IDS]))
        syn_in, syn_out = kg.names(cin), kg.names(cout)

        # 1+2: scorer_miss / id_mismatch, from the best run step
        best = (99, "")
        for v in view:
            for rev in (False, True):
                a, b = (v["outputs"], v["inputs"]) if rev else (v["inputs"], v["outputs"])
                aa, ba = (v["outputs_all"], v["inputs_all"]) if rev else (v["inputs_all"], v["outputs_all"])
                ti, wi = side_tier(ins, gin, syn_in, a, aa)
                to, wo = side_tier(outs, gout, syn_out, b, ba)
                if max(ti, to) >= 9:
                    continue
                t = max(ti, to) + (0.5 if rev else 0)
                why = "; ".join(w for w in (wi, wo) if w) or "tier-0 sides"
                if rev:
                    if not v["rev"]:
                        if best[0] > 50:
                            best = (50, "other:run step " + v["rid"] + " runs the opposite way (not reversible)")
                        continue
                    why += "; reverse of the run step (reversible)"
                if t < best[0]:
                    best = (t, f"{v['rid']}: {why}")
        if best[0] <= 3.7:
            out.append((label, "scorer_miss" if best[0] <= 1.7 else "id_mismatch", f"run step {best[1]}"))
            continue
        ev = spans(gi, gsteps, rsteps, view)
        if ev:
            out.append((label, "finer_split", ev))
            continue
        # 4: db_not_pulled: every KEGG reaction that joins a gold input and a gold output
        cands = {}  # rid -> (ci, co, input on the left)
        for ci in cin:
            for co in cout:
                for rid in sorted(kg.reactions_of(ci) & kg.reactions_of(co)):
                    rn = kg.reaction(rid)
                    fwd = ci in rn["left"] and co in rn["right"]
                    if fwd or (ci in rn["right"] and co in rn["left"] and rid not in cands):
                        cands[rid] = (ci, co, fwd)
        order = sorted(cands, key=lambda r: not cands[r][2])  # input on the left first
        todo = [r for r in order if r not in acc or " possible:" in acc[r]]  # a possible step is not a pulled step
        ok = [r for r in todo if kg.organism_has(kg.reaction(r)["ecs"])]
        if ok:
            r = ok[0]
            out.append((label, "db_not_pulled", f"KEGG {r} ({cands[r][0]} -> {cands[r][1]}, EC {','.join(kg.reaction(r)['ecs']) or 'none'}) "
                        f"is not in the run as a step{' (only in possible step ' + acc[r].split(' ')[0] + ')' if r in acc else ''}; agent kegg queries: {queried[:4]}"))
            continue
        if order and not todo:  # the run cites every candidate as a step, in another direction or with other compounds
            found = f"KEGG {order[0]} is in the run as {acc[order[0]]}, which the scorer does not count as this gold step"
        elif todo:
            found = f"KEGG {todo[0]} joins them but has no {kg.organism} gene for its EC"
        else:
            found = "KEGG has no reaction joining them"
        names = ins + outs + syn_in + syn_out
        hit = in_text(names, ntext, rtext)
        if not hit:
            out.append((label, "not_in_text", f"none of {len(set(names))} names/synonyms occur in papers/*.txt ({len(text)} chars)"))
            continue
        why = best[1][6:] if best[0] == 50 else found
        if best[0] != 50 and found.startswith("KEGG has no"):
            why = f"paper text mentions '{hit}' but the run has no step linking these compounds, and {found}"
        out.append((label, "other", why))
    return out


def read_runlist(path: str) -> dict[str, Path]:
    runs = {}
    for line in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
        m = re.match(r"^(\S+)\s.*\brun=(\S.*?)\s*$", line)
        if m:
            runs[m.group(1)] = Path(m.group(2).replace("\\", "/"))
    return runs


def main(argv: list[str]) -> int:
    if argv == ["--selftest"]:
        assert loose("(S)-Abscisic acid") == loose("Abscisate") and norm("(S)-Abscisic acid") != norm("Abscisate")
        assert bare("beta-D-Galactose") == bare("D-Galactose") and bare("alpha-Carotene") != bare("beta-Carotene")
        assert loose("1,7-dimethylxanthine") != loose("3,7-dimethylxanthine")
        return print("ok") or 0
    ap = argparse.ArgumentParser()
    ap.add_argument("runlist")
    ap.add_argument("--csv"); ap.add_argument("--md")
    a = ap.parse_args(argv)
    from t2pw_slim.lookup.net import fetcher
    f = fetcher(os.environ.get("SLIM_CACHE_DIR", str(HERE.parents[1] / ".cache")))
    rows = {r["key"]: r for r in csv.DictReader(open(HERE / "set.csv", encoding="utf-8"))}
    lines, table, tot, bad = [], [], Counter(), 0
    for key, run in read_runlist(a.runlist).items():
        row = rows.get(key)
        gold_file = HERE.parent / "gold" / f"{row['pathbank']}.json" if row and row["pathbank"] else None
        if not (run / "pathway.json").exists() or not gold_file or not gold_file.exists():
            table.append((key, None, Counter()))
            continue
        gold = json.loads(gold_file.read_text(encoding="utf-8"))
        try:
            res = classify_run(run, gold, Kegg(f, row["organism"]))
        except FetchError as e:
            print(f"kegg_error in {key}: {e}", file=sys.stderr)
            table.append((key, "kegg_error", Counter()))
            bad = 1
            continue
        c = Counter(l for _, l, _ in res)
        tot.update(c)
        table.append((key, len(res), c))
        lines += [(key, g, l, e) for g, l, e in res]
    head = "| row | missed | " + " | ".join(LABELS) + " |\n|---|---|" + "---|" * len(LABELS)
    body = [f"| {k} | {'no run/gold' if n is None else n} | " + " | ".join(str(c[l]) for l in LABELS) + " |" for k, n, c in table]
    body.append(f"| **total** | {sum(tot.values())} | " + " | ".join(str(tot[l]) for l in LABELS) + " |")
    md = head + "\n" + "\n".join(body)
    print(md)
    a.md and Path(a.md).write_text(md + "\n", encoding="utf-8")
    if a.csv:
        with open(a.csv, "w", encoding="utf-8", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["row", "gold_step", "label", "evidence"])
            w.writerows(lines)
    return bad


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
