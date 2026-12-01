import json
from pathlib import Path
c = Path("C:/t/vis19/data/compound_confirmations.json")
d = json.loads(c.read_text(encoding="utf-8"))
d["rows"].append({
    "name": "molybdenum cofactor",
    "pathbank_compound_id": 1491,
    "pathbank_name": "Molybdopterin",
    "verdict": "different",
    "reason": "VIS-19 eye audit: PathBank lists 'Molybdenum cofactor' and 'Moco' as synonyms of molybdopterin (MPT, the "
              "metal-free pterin ligand); the molybdenum cofactor is MPT with molybdenum bound (Mo-MPT), a different "
              "compound (the same kind of PathBank synonym error as menaquinone -> menadione). The stored corpus writes no "
              "id for Moco (corpus 11 / 118); without this row the full name would add 1491, a gain that cannot be confirmed."})
d["description"] = d["description"].replace(" VIS-19 added one 'different' row (molybdenum cofactor -> 44506) from its gain eye audit.",
                                            " VIS-19 added two 'different' rows (molybdenum cofactor -> 44506, -> 1491) from its gain eye audit.")
c.write_text(json.dumps(d, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
t = Path("C:/t/vis19/tests/test_vis19_full_name_match.py")
u = t.read_text(encoding="utf-8")
start = u.index("def test_moco_keeps_molybdopterin_because_a_reviewed_row_refuses_44506")
end = u.index("def test_dhb_and_l_ops_are_refused")
new = '''def test_moco_gets_no_id_because_reviewed_rows_refuse_both_rows(tmp_path) -> None:
    """The row named "molybdenum cofactor" (44506) carries molybdopterin's data, and Molybdopterin (1491) lists
    "Molybdenum cofactor" as a PathBank synonym; two reviewed ``different`` rows (VIS-19 eye audit) refuse both, so Moco
    gets no id, as the stored corpus has it (corpus 11 / 118): no gain that cannot be confirmed."""
    row = _map(["Moco"], "Molybdenum cofactor (Moco) is then inserted.", tmp_path)["Moco"]
    assert _pid(row) is None and _decision(row) == "none"
    rows = [{"pathbank_compound_id": 44506, "name": "molybdenum cofactor", "mapped_ids": {"chebi": "2137"}},
            {"pathbank_compound_id": 1491, "name": "Molybdopterin", "mapped_ids": {"kegg": "C05924"}}]
    assert full_name_choice("molybdenum cofactor", rows) is None


'''
u = u[:start] + new + u[end:]
t.write_text(u, encoding="utf-8", newline="\n")
print("ok")
