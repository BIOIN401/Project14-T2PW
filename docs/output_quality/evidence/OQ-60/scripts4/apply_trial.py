import sys
p = sys.argv[1]
s = open(p, encoding="utf-8", newline="").read()
crlf = s.count("\r\n")
s = s.replace("\r\n", "\n")


def sub(old, new, count=1):
    global s
    assert s.count(old) == count, (s.count(old), old[:80])
    s = s.replace(old, new)


# 1 entity hover info and single-protein complex
sub('''                rec["_syn"] = {_norm(s) for s in _list(row.get("synonyms"))} - {""}  # the row's OWN synonym list (not raw_name or short_name)
                seen[n] = rec
''', '''                info = _hover(row, etype)
                if info:
                    rec["info"] = info
                if info.get("single"):
                    rec["single_protein"] = True  # a complex of exactly one protein is drawn as that protein (OQ-60)
                rec["_syn"] = {_norm(s) for s in _list(row.get("synonyms"))} - {""}  # the row's OWN synonym list (not raw_name or short_name)
                seen[n] = rec
''')
# 2 report keys
sub('''"step_places": res.report["step_places"], "pathway_place": res.report["pathway_place"]}''',
    '''"step_places": res.report["step_places"], "pathway_place": res.report["pathway_place"],
                              "enzymes_not_drawn": [], "stoichiometry_not_drawn": []}  # OQ-60''')
# 3 place_is_default on a state
sub('''            "cell_type_key": component("cell_types", pl.group if pl else "", "ct"), "place": pl.name if pl else ""})
''', '''            "cell_type_key": component("cell_types", pl.group if pl else "", "ct"), "place": pl.name if pl else "",
            **({"place_is_default": True} if raw.get("subcellular_location_is_default") is True else {})})  # OQ-12 (OQ-60: carried, not worked out)
''')
# 4 reactions
sub('''             "left": [], "right": [], "enzymes": [], "regulators": [], "spontaneous": False}
        for side, f in (("left", "inputs"), ("right", "outputs")):
            r[side] = [ref(e) for e in (E.resolve(n, "reaction_member") for n in _participants(raw.get(f))) if e]
''', '''             "left": [], "right": [], "enzymes": [], "regulators": [], "spontaneous": False}
        # OQ-60. Reversible is drawn when the paper stated it: ``reversible: true`` (OQ-30), or a direction the payload itself says is
        # both ways. ``reversible: false`` is a statement too and wins over a "both" direction. Never taken from a database record.
        if raw.get("reversible") is True:
            r["direction"] = "<>"
        elif raw.get("reversible") is False and r["direction"] == "<>":
            r["direction"] = ">"
        notes = _participant_notes(raw, kept, E.resolve, report, r["name"], ridx)
        for side, f in (("left", "inputs"), ("right", "outputs")):
            r[side] = []
            for slot, n in _slotted(raw.get(f)):
                e = E.resolve(n, "reaction_member")
                if e:
                    r[side].append(dict(ref(e), **notes.get(("input" if side == "left" else "output", slot), {})))
        comp = raw.get("completion") if isinstance(raw.get("completion"), dict) else None
        if comp and comp.get("source") in ("rhea", "rhea_generic", "none"):  # OQ-40: what the database did for this step
            r["completion"] = {k: comp[k] for k in ("source", "rhea_id", "ec", "enzyme", "reason") if comp.get(k)}
        mismatched = {_norm(f.get("enzyme")): f for f in _list(raw.get("flags")) if isinstance(f, dict)
                      and _c(f.get("flag") or f.get("type") or f.get("kind")) == "enzyme_mismatch" and _norm(f.get("enzyme"))}
        done_mm: set = set()
''')
sub('''            if e and e["entity_type"] in ("protein", "protein_complex") and ref(e) not in r["enzymes"]:
                r["enzymes"].append(ref(e))
        dm["processes"]["reactions"].append(r)
''', '''            if e and e["entity_type"] in ("protein", "protein_complex"):
                mm = mismatched.get(_norm(e["name"])) or mismatched.get(_norm(name))
                if mm:
                    done_mm.add(id(mm))
                    # OQ-41: an enzyme whose EC does not fit the step's database record is not a catalyst of it. It is not drawn as one; the
                    # step says so in its hover text, and the report names it.
                    _mismatch(r, report, ridx, mm, e["name"], ref(e))
                elif not any((x["entity_type"], x["entity_key"]) == (e["entity_type"], e["key"]) for x in r["enzymes"]):
                    x = ref(e)
                    if _prov(actor):  # OQ-20: an actor put back, or one the extraction only inferred, keeps its label
                        x["provenance"] = _prov(actor)
                    if isinstance(actor, dict) and actor.get("alternative_group") not in (None, ""):  # OQ-41: enzymes of one group are either / or
                        x["alternative_group"] = str(actor["alternative_group"])
                    r["enzymes"].append(x)
        for mm in mismatched.values():  # OQ-41 moves such an enzyme out of the step's enzyme list: only its flag is left, and it is still noted
            if id(mm) not in done_mm:
                e = E.resolve(_c(mm.get("enzyme")), "enzyme", make=False)
                _mismatch(r, report, ridx, mm, _c(mm.get("enzyme")), ref(e) if e and e["entity_type"] in ("protein", "protein_complex") else {})
        dm["processes"]["reactions"].append(r)
''')
# 5 transports
sub('''             "name": plan["name"], "transport_elements": [], "transporters": []}
        if plan["withheld"]:
            continue
''', '''             "name": plan["name"], "transport_elements": [], "transporters": []}
        if plan["withheld"]:
            continue
        if _prov(raw):  # OQ-42: a transport the pipeline inferred (nothing stated in the paper); ``basis`` is its stated reason
            t["provenance"] = _prov(raw)
            inf = raw.get("inferred_transport") if isinstance(raw.get("inferred_transport"), dict) else {}  # OQ-42: the stage's own record
            if _c(inf.get("basis")):
                t["basis"] = _c(inf.get("basis"))
''')
sub('''            t["transporters"].append(dict(ref(x["rec"]), biological_state_key=skey(x["place"]), **tag(x["place"])))''',
    '''            t["transporters"].append(dict(ref(x["rec"]), biological_state_key=skey(x["place"]), **tag(x["place"]),
                                          **({"provenance": x["prov"]} if x.get("prov") else {})))  # OQ-60''')
sub('''                    plan["transporters"].append({"rec": e, "place": sp})''', '''                    plan["transporters"].append({"rec": e, "place": sp, "prov": _prov(actor)})  # OQ-60: the actor's label''')
# 6 mentioned_not_placed
sub('''    dm["folded_rows"] = report["merged_named_rows"]
    dm["location_merges"]''', '''    # OQ-20: what the paper names but assigns to no step. Listed under the legend, never a node (the renderer drops a name it does draw).
    seen_mnp: set = set()
    mnp = []
    for it in _list(kept.get("mentioned_not_placed")):
        nm = _c(it.get("name")) if isinstance(it, dict) else ""
        if nm and _norm(nm) not in seen_mnp:
            seen_mnp.add(_norm(nm))
            mnp.append({"name": nm, "role": _c(it.get("role")).lower(), "entity_type": _c(it.get("entity_type"))})
    if mnp:
        dm["mentioned_not_placed"] = mnp
    dm["folded_rows"] = report["merged_named_rows"]
    dm["location_merges"]''')
s = s.replace("\n", "\r\n") if crlf == s.count("\n") + 0 and crlf else s
open(p, "w", encoding="utf-8", newline="").write(s)
print("ok")
