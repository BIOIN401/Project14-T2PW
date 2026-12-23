"""What a database record says, for backed.py: KEGG, Rhea, Reactome, Plant Reactome and the AraCyc equation in an
evidence note, each as (left compound keys, right compound keys, EC numbers, spontaneous)."""
from __future__ import annotations

import csv
import re

from score import loose_name, norm  # backed.py puts tests/set and slim on the path

from t2pw_slim.lookup import plantcyc, reactome, sources
from t2pw_slim.lookup.http import FetchError
from t2pw_slim.lookup.kegg_parse import BASE, entries, equation

FULL_EC = re.compile(r"\d+\.\d+\.\d+\.\d+")


def keys_of(names, ids=()) -> set[str]:
    out = {k for n in names if n for k in (norm(n), loose_name(n)) if len(k) > 2}
    return out | {str(i).upper() for i in ids if i}


class Records:
    """The records a step cites, read once: {(db, accession): (left, right, ecs, spontaneous)} or None (unreadable)."""

    def __init__(self, f):
        self.f, self.memo, self._cpd, self._ids = f, {}, None, {}

    def text(self, path: str) -> str:
        got = self.f.get_text(BASE + path) or ""
        if not got and path.startswith("list/"):
            raise FetchError(f"KEGG gave an empty list for {path}")
        return got

    def cpd(self, cid: str) -> set[str]:
        if self._cpd is None:
            rows = (ln.partition("\t") for ln in self.text("list/compound").splitlines())
            self._cpd = {a.split(":")[-1]: b.split("; ") for a, _, b in rows}
        return keys_of(self._cpd.get(cid, []), [cid])

    def ids(self, keys: set[str]) -> set[str]:
        """KEGG compounds under any of these names or ids."""
        if not self._ids:
            self.cpd("")
            for cid, names in self._cpd.items():
                for k in keys_of(names, [cid]):
                    self._ids.setdefault(k, set()).add(cid)
        return {c for k in keys for c in self._ids.get(k, ())}

    def load(self, want: set[tuple[str, str]]) -> None:
        kegg = sorted(a for d, a in want if d == "KEGG" and re.fullmatch(r"R\d{5}", a))
        for rid, e in entries(self.f, "rn", kegg).items():
            left, right = ([self.cpd(c) for c, _ in s] for s in equation(" ".join(e.get("EQUATION", []))))
            ecs = [x for ln in e.get("ENZYME", []) for x in ln.split()]
            spont = bool(re.search(r"(?i)spontaneous|non-?enzymatic", " ".join(e.get("COMMENT", []))))
            self.memo["KEGG", rid] = (left, right, ecs, spont)
        rhea = sorted(a for d, a in want if d == "Rhea")
        for i in range(0, len(rhea), 40):
            tsv = self.f.get_text(sources.RHEA, {"query": " OR ".join(a.lower() for a in rhea[i:i + 40]), "format": "tsv",
                                                 "columns": "rhea-id,equation,chebi-id,ec", "limit": 100}) or ""
            if not tsv.startswith("Reaction identifier"):
                raise FetchError("Rhea gave no table")
            for row in csv.DictReader(tsv.splitlines(), delimiter="\t"):
                if len(eq := row["Equation"].split(" = ")) != 2:
                    continue
                sides = [[re.sub(r"^(\d+|n|\d*n[+-]\d+) ", "", p) for p in s.split(" + ")] for s in eq]
                chebi, n = (row["ChEBI identifier"] or "").split(";"), len(sides[0]) + len(sides[1])
                it = iter(chebi if len(chebi) == n else [""] * n)
                left, right = ([keys_of([n], [next(it)]) for n in s] for s in sides)
                self.memo["Rhea", row["Reaction identifier"]] = (left, right, FULL_EC.findall(row.get("EC number") or ""), False)

    def get(self, ev: dict):
        db, acc = ev.get("db"), ev.get("accession") or ""
        if db == "PlantCyc":
            eq = re.sub(r"^.*?data dump[^)]*\): ", "", ev.get("note") or "")
            if len(sides := plantcyc.ARROW.split(eq, maxsplit=1)) != 2:
                return None
            left, right = ([keys_of([n]) for n, _ in plantcyc._side(s)] for s in sides)
            return left, right, FULL_EC.findall(acc), False
        if db in reactome.SITES and (db, acc) not in self.memo:
            base = reactome.SITES[db]
            r = self.f.get_json(base + f"data/query/enhanced/{acc}") or {}
            left, right = ([keys_of(e["syns"] + [e["name"]], [e["chebi"]]) for x in r.get(k) or []
                            for e in [reactome._entity(self.f, base, x)]] for k in ("input", "output"))
            self.memo[db, acc] = (left, right, [], False) if left and right else None
        return self.memo.get((db, acc))
