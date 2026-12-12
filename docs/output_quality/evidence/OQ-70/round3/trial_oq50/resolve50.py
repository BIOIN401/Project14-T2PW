"""Resolve the 8 remaining conflict hunks of sbml.py in the OQ-50 trial tree (scratch only)."""
import re
import sys

path = sys.argv[1]
src = open(path, encoding="utf-8").read()
pat = re.compile(r"<<<<<<< HEAD\n(.*?)=======\n(.*?)>>>>>>> oq/OQ-70-sbml\n", re.S)
hunks = pat.findall(src)
assert len(hunks) == 8, len(hunks)

NEW4 = '''        co = self._coefficients(rx)  # OQ-70: where a coefficient can come from (the paper's stated_stoichiometry, the Rhea record)
        for tag, key in (("listOfReactants", "reactants"), ("listOfProducts", "products")):
            els = []
            side = "input" if tag == "listOfReactants" else "output"
            for (ref, e), idx in zip(st[key], st["slots"][key]):  # idx = the entry's position in the payload's inputs / outputs: the record's `slot`
                s = self.sp(e, lk)
                coef = self._coef(co, side, idx, ref, e)
                els.append(self._spref("speciesReference", s, coef, co["comp"], coef.get("label") or ref.entity.prov.label))
                rec[key].append(s)
'''
NEW5 = '''        mods, seen, cats, cat_lbl = [], set(), [], {}
        for ref, e, dflt in st["mods"]:
'''
NEW6 = '''        tid, mid = "t_%d" % i, "m_t_%d" % i
        for x, e in st["transporters"]:
            s = self.sp(e, self._lk(x["place"]))
            ref = self._ref_of(e, t.transporters, "transporter")
            # OQ-70: never the catalyst term. The role is SBO:0000019 plus `t2pw:transporter` (see sbo.MODIFIER for why not SBO:0000284)
            m = self._modifier(s, ref, seen, "transporter", term=S.MODIFIER, label=None if ref is not None else Prov(label="unknown"),
                               extra=[El("t2pw:transporter")])
'''
NEW7 = '''                                               El("t2pw:provenance", {"label": label}),
                                               *inferred,
                                               El("t2pw:placeBasis", {"side": "from", "basis": fr.basis}, text=fr.why),
                                               El("t2pw:placeBasis", {"side": "to", "basis": to.basis}, text=to.why),
'''
NEW8 = '''        sa = self.species.get((es.n, self.canon.get(self._lk(st["pa"]), self._lk(st["pa"])))) if st else None
        sb = self.species.get((et.n, self.canon.get(self._lk(st["pb"]), self._lk(st["pb"])))) if st else None
        rxs = self.ix_rx.get(j, [])
        # OQ-70 item 4: a signed link whose target catalyses a written reaction is also a modifier on each such reaction (never on a transport);
        # any other link (no sign, an operon or gene target that no reaction uses) is written here only, and no species is made for it
        why = None if rxs else ("the link has no sign (neither activation nor inhibition)" if sign == "unsigned" or kind not in ("activation", "inhibition")
                                else "an end is not a declared entity" if es is None or et is None
                                else "the link joins an entity to itself: it regulates no other participant" if es is et
                                else "the target is the transporter of a transport and of no reaction: a regulator is written on reactions, not on transports "
                                     "(the drawing and the SBGN export carry none there)" if any(x is et for tt in self.tr if tt for _, x in tt["transporters"])
                                else "the target is the catalyst of no written reaction")
        return El("t2pw:interaction", {"id": "i_%d" % (j + 1), "source": es.eid if live(es) else None, "target": et.eid if live(et) else None,
                                        "sourceName": s, "targetName": t,
                                        "sourceSpecies": sa["id"] if sa else None, "targetSpecies": sb["id"] if sb else None,
'''


def rm_between(text, start, end):
    i, j = text.index(start), text.index(end)
    assert i < j
    return text[:i] + text[j:]


theirs3 = hunks[2][1]
theirs3 = rm_between(theirs3, "    def _place_basis(", "    def _completion_els(")
theirs3 = theirs3.replace(
    "def _regulator_mods(self, targets: List[Tuple[_Ent, str]], step: str, seen: set, place: Any)",
    "def _regulator_mods(self, targets: List[Tuple[_Ent, str]], step: str, seen: set)")
assert "place(es)" in theirs3
theirs3 = theirs3.replace("s = self.sp(es, place(es))",
                          "s = self.sp(es, self._lk(self.ix[j][\"pa\"]))  # OQ-50: where the drawing draws the link's source end")
assert "self.ix[j]" in theirs3
new3 = hunks[2][0] + "\n" + theirs3 + '''
    def _ref_of(self, e: _Ent, refs: Any, role: str) -> Any:
        """The row of a step's list of actors (its transporters) that the resolved entity ``e`` is: it carries the actor's provenance label."""
        for r in refs or []:
            v = r.entity.value
            rc = self.res.ents.resolve(v, role, "", make=False) if isinstance(v, str) and v.strip() else None
            if rc is not None and self.by_rec.get(rc["key"]) is e:
                return r
        return None
'''

resolved = [
    "",                                                  # 1 pick / _reg_place / _near: gone (OQ-50 has no stated-placement lists)
    hunks[0][0] + hunks[0][1] if False else None,        # placeholder, replaced below
]
# hunk order in the file: 1 pick/_near, 2 species_el, 3 methods, 4 reaction sides, 5 mods loop, 6 transporters, 7 transport annotation, 8 interaction
resolved = ["", hunks[1][0] + hunks[1][1], new3, NEW4, NEW5, NEW6, NEW7, NEW8]
it = iter(resolved)
out = pat.sub(lambda m: next(it), src)

# non-conflict edits
def rep(old, new, count=1):
    global out
    assert out.count(old) == count, (old[:60], out.count(old))
    out = out.replace(old, new)

rep('''            st: Dict[str, Any] = {"place": sp, "reactants": [], "products": [], "mods": [], "notes": []}
            for key, lst in (("reactants", rx.reactants), ("products", rx.products)):
                for ref in lst or []:''',
    '''            st: Dict[str, Any] = {"place": sp, "reactants": [], "products": [], "mods": [], "notes": [], "slots": {"reactants": [], "products": []}}
            for key, lst in (("reactants", rx.reactants), ("products", rx.products)):
                for idx, ref in enumerate(lst or []):  # OQ-70: idx = the entry's position in the payload's inputs / outputs (a Rhea record's `slot`)''')
rep('''                    st[key].append((ref, e))''', '''                    st[key].append((ref, e))
                    st["slots"][key].append(idx)''')
rep("        rm, rr = self._regulator_mods([(e, cat_lbl[e.n]) for e in cats], rid, seen, lambda es: self._reg_place(es, hint, near, rplace))",
    "        rm, rr = self._regulator_mods([(e, cat_lbl[e.n]) for e in cats], rid, seen)")
rep('''        extra.append(El("t2pw:placeBasis", {"basis": self._place_basis(st, hint, est)}))\n''', "")
# _lookup / _regulators on the resolved model
out = rm_between(out, "    def _lookup(self, name: Any)", "    def _regulators(self)")
rep('''        for j, ix in enumerate(self.m.interactions or []):
            es, et = self._lookup(_str(ix.source)), self._lookup(_str(ix.target))
''', '''        for j, ix in enumerate(self.m.interactions or []):
            st = self.ix[j] if j < len(self.ix) else None  # OQ-50: the two entities the drawing draws the link between
            es, et = (st["a"], st["b"]) if st else (None, None)
''')
rep('''        out = {_lkey(e.name)}
        for v in [o.extras.get("raw_name")]''', '''        out = {_lkey(e.name)} | {_lkey(n) for n in e.row_names} | ({_lkey(e.db_name)} if e.db_name else set())
        for v in [o.extras.get("raw_name")]''')
open(path, "w", encoding="utf-8", newline="").write(out)
print("ok", len(out.splitlines()))
