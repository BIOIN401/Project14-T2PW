"""VIS-14: a protein with a short name (EntC, TonB, holo-EntB) is drawn by PathWhiz from gene-name (label-type "gene"),
because PathWhiz's importer overwrites a UniProt protein's name with UniProt's long name. The name and ids stay."""
from types import SimpleNamespace

from t2pw.pwml.writer import DeterministicPwmlBuilder

_run = DeterministicPwmlBuilder._short_protein_labels


def _run_on(proteins, locs):
    ns = SimpleNamespace(section_items={"proteins": proteins, "protein-locations": locs})
    _run(ns)
    return proteins, locs


def _p(i, name):
    return {"id": i, "name": name, "uniprot-id": "P0AEJ2", "ec-numbers": []}


def _l(i, pid, lt="subunit"):
    return {"id": i, "protein-id": pid, "label-type": lt}


def test_short_name_is_written_as_label_and_full_name_kept():
    prots, locs = _run_on([_p(1, "EntC"), _p(2, "holo-EntB")], [_l(10, 1), _l(11, 2)])
    assert [l["label-type"] for l in locs] == ["gene", "gene"]
    assert [p["gene-name"] for p in prots] == ["EntC", "holo-EntB"]
    assert [p["name"] for p in prots] == ["EntC", "holo-EntB"]
    assert prots[0]["uniprot-id"] == "P0AEJ2" and prots[0]["id"] == 1


def test_long_names_complex_labels_and_none_are_untouched():
    prots, locs = _run_on([_p(1, "Isochorismate synthase EntC"), _p(2, "EntB"), _p(3, "TonB"), _p(4, "")],
                          [_l(10, 1), _l(11, 2, "protein"), _l(12, 3, "none"), _l(13, 4)])
    assert [l["label-type"] for l in locs] == ["subunit", "protein", "none", "subunit"]
    assert all("gene-name" not in p for p in prots)
