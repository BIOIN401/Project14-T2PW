"""Sort the gold steps a run missed by cause. No LLM calls; KEGG goes through the cached fetcher.

    python tests/set/misses.py RUNLIST [--csv out.csv] [--md out.md]

RUNLIST is the stdout of checks_live/pathways.py: every line with ``<key> ... run=<folder>`` names a run (the last
line of a key wins). Gold comes from set.csv + tests/gold. "Missed" is exactly score.py's rule (gold_side, run_steps,
both from score.py, unchanged). Each missed gold step gets ONE label, tested in this order, the first that holds:

  scorer_miss   a stated/filled run step has this chemistry but score.py does not count it: the compound names agree
                once stereo prefixes, locants, charge, "-ate"/"-ic acid" and Greek letters are ignored, or they agree
                when the run step's currency molecules are kept (run_steps drops them), or the step is the reverse
                of the gold step and the reaction is reversible.
  id_mismatch   a run step has the chemistry, but a compound has other names/ids: it is a KEGG synonym of a gold
                compound (gold ids -> KEGG entry NAME), or it differs only by an alpha/beta anomer mark (beta-D-galactose vs D-galactose).
  finer_split   one run step spans a chain of 2+ gold steps (its input is the input of gold step a, its output the
                output of gold step b, b reachable from a) and the missed step lies on that chain.
  db_not_pulled KEGG has a reaction with a gold input and a gold output (compound ids from the gold, ChEBI mapped to
                KEGG through conv/chebi), the organism has a gene for its EC (or it has no EC), and no reaction
                accession of the run is that reaction.
  not_in_text   no main compound of the step (gold names + KEGG synonyms) occurs in the paper text of the run folder.
  other         the rest, with a one-line reason.

What a run folder holds: papers/*.txt (full text, or the abstract when the run was abstract_only), llm/*.json (the
model's answers), agent.jsonl (the tool calls: query, ids found, size; NOT the tool reply text), search.json,
pathway.json. So "text the run read" is papers/*.txt; the agent's replies are not kept.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import os
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))
from score import CURRENCY, CURRENCY_IDS, GREEK, gold_side, norm, run_steps  # noqa: E402

LABELS = ["scorer_miss", "id_mismatch", "finer_split", "db_not_pulled", "not_in_text", "other"]
KEGG = "https://rest.kegg.jp/"
CID, RID = re.compile(r"\bC\d{5}\b"), re.compile(r"\bR\d{5}\b")


# ---------- small helpers ----------
def loose(name: str) -> str:
    """Name key that ignores what score.norm keeps: stereo/locant groups, charge, -ate/-ic acid, d-/l-/cis-/trans-."""
    s = (name or "").lower()
    for g, w in GREEK.items():
        s = s.replace(g, w)
    s = re.sub(r"[\(\[][\d,'+\-a-z ]{0,12}[\)\]]-?", " ", s) if re.search(r"[\(\[][\d,'+\-a-z ]{0,12}[\)\]]", s) and len(s) > 8 else s
    s = re.sub(r"(?<![a-z])(all|cis|trans|dl|d|l|meso)-", "", s)
    s = re.sub(r"\s+acid\b", "", s)
    s = re.sub(r"(ic|ate|ium|ion)\b", "", s)
    return re.sub(r"[^a-z0-9]+", "", s)


def bare(name: str) -> str:
    """loose() without the anomer mark: beta-D-galactose and D-galactose agree (alpha-carotene and beta-carotene do not)."""
    s = (name or "").lower()
    for g, w in GREEK.items():
        s = s.replace(g, w)
    return loose(re.sub(r"(alpha|beta)-[dl]-", "", s))


def is_cur(name: str) -> bool:
    return (name or "").lower().strip() in CURRENCY


def gold_main(names) -> list[str]:
    ns = [n for n in names if (n or "").strip()]
    return [n for n in ns if not is_cur(n)] or ns


def run_view(pw: dict):
    """Per non-possible run reaction: dict(rid, rev, in/out main compounds, in/out all compounds), compound = (names, ids, formula)."""
    comp = {}
    for c in pw.get("compounds", []):
        names = {c.get("name", "")} | (set() if c.get("is_class") else set(c.get("synonyms", [])))
        ids = {str(c[f]).upper() for f in ("chebi", "kegg", "pathbank") if c.get(f)}
        comp[c["id"]] = ((names, ids, c.get("formula")), is_cur(c.get("name", "")) or bool(ids & CURRENCY_IDS))
    empty = ((set(), set(), None), False)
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


# ---------- KEGG (cached, network allowed) ----------
class Kegg:
    def __init__(self, f, organism: str):
        self.f, self.organism = f, organism
        self._chebi = None
        self._cpd, self._rn, self._org = {}, {}, "?"

    def text(self, path: str) -> str:
        try:
            return self.f.get_text(KEGG + path) or ""
        except Exception:
            return ""

    def chebi_to_c(self, chebi: str):
        if self._chebi is None:
            self._chebi = {}
            for line in self.text("conv/chebi/compound").splitlines():
                a, _, b = line.partition("\t")  # "cpd:C00001\tchebi:15377" or the other way round
                if a.startswith("cpd:"):
                    a, b = b, a
                self._chebi.setdefault("CHEBI:" + a[6:], b[4:])
        return self._chebi.get(chebi.upper())

    def c_ids(self, ids) -> list[str]:
        out = []
        for x in ids:
            x = str(x).upper()
            c = x if CID.fullmatch(x) else self.chebi_to_c(x) if x.startswith("CHEBI:") else None
            if c and c not in out:
                out.append(c)
        return out

    def compounds(self, cs: list[str]) -> dict:
        """C id -> {names, formula}."""
        need = [c for c in cs if c not in self._cpd]
        for i in range(0, len(need), 10):
            for blob in self.text("get/" + "+".join(need[i:i + 10])).split("\n///"):
                m = re.search(r"^ENTRY\s+(C\d{5})", blob, re.M)
                if not m:
                    continue
                nm = re.search(r"^NAME\s+(.*?)(?=^\S)", blob, re.M | re.S)
                names = [n.strip() for n in re.split(r";", re.sub(r"\s+", " ", nm.group(1))) if n.strip()] if nm else []
                fm = re.search(r"^FORMULA\s+(\S+)", blob, re.M)
                self._cpd[m.group(1)] = {"names": names, "formula": fm.group(1) if fm else None}
        return {c: self._cpd.get(c, {"names": [], "formula": None}) for c in cs}

    def reactions_of(self, c: str) -> set[str]:
        return {l.split("\t")[1][3:] for l in self.text("link/reaction/" + c).splitlines() if "\t" in l}

    def reaction(self, rid: str) -> dict:
        if rid not in self._rn:
            t = self.text("get/" + rid)
            eq = re.search(r"^EQUATION\s+(.*)$", t, re.M)
            ec = re.search(r"^ENZYME\s+(.*)$", t, re.M)
            left, _, right = (eq.group(1) if eq else "").partition("<=>")
            self._rn[rid] = {"left": set(CID.findall(left)), "right": set(CID.findall(right)),
                             "ecs": ec.group(1).split() if ec else []}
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
        return bool(self.text(f"link/{self._org}/" + "+".join("ec:" + e for e in ecs[:10]).strip()).strip())


# ---------- the labels ----------
def side_tier(gnames, gkeys, gsyn, rside: list, rall: list) -> tuple[int, str]:
    """Best way a run side matches a gold side: 0 exact (score keys), 1 loose name / currency kept, 2 KEGG synonym,
    3 same name without the alpha/beta anomer mark, 9 none."""
    gl = {loose(n) for n in gnames} - {""}
    gs = {norm(n) for n in gsyn} | {loose(n) for n in gsyn}
    gb = {bare(n) for n in gnames} - {""}
    best = (9, "")
    for tier, comps in ((1, rside), (1.2, rall)):
        for names, ids, _ in comps:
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
        for a in range(n):
            if keys[a][0] & rin:
                for b in range(n):
                    L = D[a][b]
                    if 2 <= L <= 3 and keys[b][1] & rout and D[a][g] + D[g][b] - 1 == L:
                        chain = set().union(*(keys[x][0] | keys[x][1] for x in range(n) if D[a][x] + D[x][b] - 1 == L))
                        if any(not ({norm(m) for m in names} | ids) & chain for names, ids, _ in view[k]["inputs"] + view[k]["outputs"]):
                            continue
                        return f"run step #{k} goes in one step from the input of gold step {a} to the output of gold step {b} ({L} gold steps)"
    return ""


def run_chain(g, rsteps_keys, gin, gout) -> str:
    """Reverse case for `other`: the run has the gold step as 2+ small steps."""
    nxt = defaultdict(set)
    for i, (_, o) in enumerate(rsteps_keys):
        for j, (n, _) in enumerate(rsteps_keys):
            if i != j and o & n:
                nxt[i].add(j)
    for a, (ri, _) in enumerate(rsteps_keys):
        if not ri & gin:
            continue
        seen, todo = {a}, [a]
        while todo:
            x = todo.pop()
            for j in nxt[x]:
                if j not in seen:
                    seen.add(j)
                    todo.append(j)
        if any(rsteps_keys[j][1] & gout for j in seen if j != a):
            return "run has it as a chain of smaller steps"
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


def paper_text(run: Path) -> str:
    return "\n".join(p.read_text(encoding="utf-8", errors="replace") for p in sorted((run / "papers").glob("*.txt")))


def log_text(run: Path) -> str:
    f = run / "agent.jsonl"  # queries and the agent's reasons; the tool replies are not kept
    return f.read_text(encoding="utf-8", errors="replace") if f.exists() else ""


def in_text(names, ntext: str, rtext: str) -> str:
    for n in names:
        k = norm(n)
        if len(k) >= 5 and k in ntext or (3 <= len(k) < 5 and re.search(r"(?<![a-z0-9])" + re.escape(n.lower()) + r"(?![a-z0-9])", rtext)):
            return n
    return ""


def classify_run(run: Path, gold: dict, kg: Kegg) -> list[tuple[str, str, str]]:
    pw = json.loads((run / "pathway.json").read_text(encoding="utf-8"))
    view, rsteps = run_view(pw), run_steps(pw)
    acc = accessions(pw)
    text, log = paper_text(run), log_text(run)
    ntext, rtext = norm(text + "\n" + log), (text + "\n" + log).lower()
    gsteps = gold.get("steps", [])
    queried = []
    if (run / "agent.jsonl").exists():
        for l in (run / "agent.jsonl").read_text(encoding="utf-8").splitlines():
            try:
                d = json.loads(l)
                queried.append(f"{d['tool']}:{(d.get('args') or {}).get('q', '')}")
            except (ValueError, KeyError):
                pass
    out = []
    for gi, g in enumerate(gsteps):
        gin = gold_side(g.get("inputs", []), g.get("input_chebi", []))
        gout = gold_side(g.get("outputs", []), g.get("output_chebi", []))
        if any(gin & ri and gout & ro for ri, ro in rsteps):
            continue  # found
        label = " + ".join(g.get("inputs", [])) + " -> " + " + ".join(g.get("outputs", []))
        ins, outs = gold_main(g.get("inputs", [])), gold_main(g.get("outputs", []))
        cin, cout = kg.c_ids(g.get("input_chebi", [])), kg.c_ids(g.get("output_chebi", []))
        cin_m = [c for c in cin if c not in CURRENCY_IDS] or cin  # carrier ids would match every step
        cout_m = [c for c in cout if c not in CURRENCY_IDS] or cout
        info_in, info_out = kg.compounds(cin_m), kg.compounds(cout_m)
        syn_in = [n for v in info_in.values() for n in v["names"]]
        syn_out = [n for v in info_out.values() for n in v["names"]]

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
        if best[0] <= 1.7:
            out.append((label, "scorer_miss", f"run step {best[1]}"))
            continue
        if best[0] <= 3.7:
            out.append((label, "id_mismatch", f"run step {best[1]}"))
            continue
        # 3: finer_split
        ev = spans(gi, gsteps, rsteps, view)
        if ev:
            out.append((label, "finer_split", ev))
            continue
        # 4: db_not_pulled
        found, absent = "", ""
        for ci in cin_m[:4]:
            ri = kg.reactions_of(ci)
            for co in cout_m[:4]:
                for rid in sorted(ri & kg.reactions_of(co)):
                    rn = kg.reaction(rid)
                    if not ((ci in rn["left"] and co in rn["right"]) or (ci in rn["right"] and co in rn["left"])):
                        continue
                    if rid in acc:
                        found = f"other:KEGG {rid} is in the run only as a possible step ({acc[rid]})" if " possible:" in acc[rid] else \
                            f"other:KEGG {rid} is in the run as {acc[rid]}, which does not match the gold step (other direction or other compounds)"
                        break
                    if not kg.organism_has(rn["ecs"]):
                        absent = absent or f"KEGG {rid} (EC {','.join(rn['ecs'])}) joins them but has no {kg.organism} gene"
                    else:
                        found = f"KEGG {rid} ({ci} <-> {co}, EC {','.join(rn['ecs']) or 'none'}) is not in the run; " \
                                f"agent kegg queries: {[q for q in queried if q.startswith('kegg')][:4]}"
                        break
                if found:
                    break
            if found:
                break
        if found and not found.startswith("other:"):
            out.append((label, "db_not_pulled", found))
            continue
        # 5: not_in_text
        names = ins + outs + syn_in + syn_out
        hit = in_text(names, ntext, rtext)
        if not hit:
            out.append((label, "not_in_text", f"none of {len(set(names))} names/synonyms occur in papers/*.txt ({len(text)} chars) or agent.jsonl"))
            continue
        # 6: other, with a reason
        why = found[6:] if found.startswith("other:") else absent
        if not why and best[0] == 50:
            why = best[1][6:]
        if not why:
            ch = run_chain(gi, rsteps, gin, gout)
            why = ch or ""
        if not why:
            possible = [r for r in pw.get("reactions", []) if r.get("status") == "possible"]
            gk = {norm(n) for n in ins + outs}
            names_of = {c["id"]: {norm(c.get("name", ""))} for c in pw.get("compounds", [])}
            for r in possible:
                ks = set().union(*(names_of.get(p["ref"], set()) for p in r.get("inputs", []) + r.get("outputs", [])))
                if len(ks & gk) >= 2:
                    why = f"run has it only as a possible step ({r['id']})"
                    break
        if not why:
            why = f"paper text or agent log mentions '{hit}' but the run has no step linking these compounds, and KEGG shows none"
        out.append((label, "other", why))
    return out


def read_runlist(path: str) -> dict[str, Path]:
    runs = {}
    for line in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
        m = re.match(r"^(\S+)\s.*\brun=(\S.*?)\s*$", line)
        if m:
            runs[m.group(1)] = Path(m.group(2).replace("\\", "/"))
    return runs


def selftest() -> None:
    assert loose("(S)-Abscisic acid") == loose("Abscisate") and norm("(S)-Abscisic acid") != norm("Abscisate")
    assert bare("beta-D-Galactose") == bare("D-Galactose") and bare("alpha-Carotene") != bare("beta-Carotene")
    assert loose("1,7-dimethylxanthine") != loose("3,7-dimethylxanthine")


def main(argv: list[str]) -> int:
    if argv == ["--selftest"]:
        selftest()
        print("ok")
        return 0
    ap = argparse.ArgumentParser()
    ap.add_argument("runlist")
    ap.add_argument("--csv")
    ap.add_argument("--md")
    a = ap.parse_args(argv)
    from t2pw_slim.lookup.net import fetcher
    f = fetcher(os.environ.get("SLIM_CACHE_DIR", str(HERE.parents[1] / ".cache")))
    rows = {r["key"]: r for r in csv.DictReader(open(HERE / "set.csv", encoding="utf-8"))}
    lines, table, tot = [], [], Counter()
    for key, run in read_runlist(a.runlist).items():
        row = rows.get(key)
        gold_file = HERE.parent / "gold" / f"{row['pathbank']}.json" if row and row["pathbank"] else None
        if not (run / "pathway.json").exists() or not gold_file or not gold_file.exists():
            table.append((key, None, Counter()))
            continue
        gold = json.loads(gold_file.read_text(encoding="utf-8"))
        res = classify_run(run, gold, Kegg(f, row["organism"]))
        c = Counter(l for _, l, _ in res)
        tot.update(c)
        table.append((key, len(res), c))
        lines += [(key, g, l, e) for g, l, e in res]
    head = "| row | missed | " + " | ".join(LABELS) + " |\n|---|---|" + "---|" * len(LABELS)
    body = [f"| {k} | {n if n is not None else 'no run/gold'} | " + " | ".join(str(c[l]) for l in LABELS) + " |" for k, n, c in table]
    body.append(f"| **total** | {sum(tot.values())} | " + " | ".join(str(tot[l]) for l in LABELS) + " |")
    md = head + "\n" + "\n".join(body)
    print(md)
    if a.md:
        Path(a.md).write_text(md + "\n", encoding="utf-8")
    if a.csv:
        with open(a.csv, "w", encoding="utf-8", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["row", "gold_step", "label", "evidence"])
            w.writerows(lines)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
