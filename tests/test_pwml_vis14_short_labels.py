"""VIS-14: a protein with a short symbol name (EntC, TonB, holo-EntB) is drawn by PathWhiz from gene-name (label-type "gene"),
because PathWhiz's importer overwrites a UniProt protein's name with UniProt's long name. The name and ids stay. A UniProt
protein is switched only when the payload holds a gene symbol for it (else PathWhiz would print "Unknown"); words
(Insulin, Fur) are not symbols; an existing gene-name is never overwritten."""
import json
from types import SimpleNamespace

import pytest

from t2pw.pwml.writer import DeterministicPwmlBuilder, _is_symbol, _known_gene_symbol

_run = DeterministicPwmlBuilder._short_protein_labels


def _run_on(proteins, locs, known=()):
    ns = SimpleNamespace(section_items={"proteins": proteins, "protein-locations": locs}, _gene_symbol_known=set(known))
    _run(ns)
    return proteins, locs


def _p(i, name, uniprot="P0AEJ2", **kw):
    return {"id": i, "name": name, "uniprot-id": uniprot, "ec-numbers": [], **kw}


def _l(i, pid, lt="subunit"):
    return {"id": i, "protein-id": pid, "label-type": lt}


def test_short_symbol_is_written_as_label_and_full_name_kept():
    prots, locs = _run_on([_p(1, "EntC"), _p(2, "holo-EntB", uniprot=None)], [_l(10, 1), _l(11, 2)], known={1})
    assert [l["label-type"] for l in locs] == ["gene", "gene"]
    assert [p["gene-name"] for p in prots] == ["EntC", "holo-EntB"]
    assert [p["name"] for p in prots] == ["EntC", "holo-EntB"]
    assert prots[0]["uniprot-id"] == "P0AEJ2" and prots[0]["id"] == 1


def test_uniprot_protein_without_a_known_symbol_keeps_subunit():  # F1: PathWhiz would print "Unknown"
    prots, locs = _run_on([_p(1, "EntC")], [_l(10, 1)], known=())
    assert locs[0]["label-type"] == "subunit" and "gene-name" not in prots[0]


def test_long_names_complex_labels_and_none_are_untouched():
    prots, locs = _run_on([_p(1, "Isochorismate synthase EntC"), _p(2, "EntB"), _p(3, "TonB"), _p(4, "")],
                          [_l(10, 1), _l(11, 2, "protein"), _l(12, 3, "none"), _l(13, 4)], known={1, 2, 3, 4})
    assert [l["label-type"] for l in locs] == ["subunit", "protein", "none", "subunit"]
    assert all("gene-name" not in p for p in prots)


@pytest.mark.parametrize("name", ["EntC", "TonB", "NDM-1", "GluTR1", "holo-EntB", "Kir2.1", "CERT", "OTOP1", "5-HT3A"])
def test_symbol_shapes(name):
    assert _is_symbol(name)


@pytest.mark.parametrize("name", ["Insulin", "Catalase", "Rhodopsin", "Thioredoxin", "Hemoglobin", "Ferredoxin", "Fur",
                                  "Prickle", "Inturned", "", "Isochorismate synthase", "Aconitate-hydratase-2-long"])
def test_words_are_not_symbols(name):
    assert not _is_symbol(name)


def test_existing_gene_name_is_never_overwritten():  # F4
    prots, locs = _run_on([_p(1, "EntC", uniprot=None, **{"gene-name": "entC"})], [_l(10, 1)])
    assert prots[0]["gene-name"] == "entC" and locs[0]["label-type"] == "subunit"


def test_every_location_of_a_protein_is_switched():  # round 2 F1: the guard is taken before the loop
    prots, locs = _run_on([_p(1, "OTOP1"), _p(2, "TcyJ", uniprot=None)], [_l(10, 1), _l(11, 1), _l(12, 1), _l(13, 2), _l(14, 2)],
                          known={1})
    assert [l["label-type"] for l in locs] == ["gene"] * 5


def test_mixed_labels_never_occur_with_an_existing_gene_name():
    prots, locs = _run_on([_p(1, "EntC", uniprot=None, **{"gene-name": "entC"})], [_l(10, 1), _l(11, 1)])
    assert [l["label-type"] for l in locs] == ["subunit", "subunit"]


def test_known_gene_symbol_is_tied_to_the_accession():
    enr = {"uniprot_gene_names": ["entC"], "uniprot_gene_acc": "P0AEJ2"}
    assert _known_gene_symbol(enr, {}, "P0AEJ2")
    assert not _known_gene_symbol(enr, {}, "P0AEJ2-2")  # isoform suffix fails closed
    assert not _known_gene_symbol(enr, {}, "p0aej2")  # case-sensitive
    assert not _known_gene_symbol({"uniprot_gene_names": ["x"], "uniprot_gene_acc": "P1"}, {}, "P2")
    assert _known_gene_symbol({}, {"gene_name": "entC", "uniprot": "P1"}, "P1")
    assert not _known_gene_symbol({}, {"gene_name": "entC", "uniprot": "P2"}, "P1")
    assert not _known_gene_symbol({"gene_name": "entC"}, {}, "P1")  # a bare record gene_name is not enough
    cand = {"candidates": [{"uniprot": "P1", "gene_name": "entC"}]}
    assert _known_gene_symbol({"mapping_meta": cand}, {}, "P1")
    assert _known_gene_symbol({"mapping_meta": json.dumps(cand)}, {}, "P1")  # a JSON string in some payloads
    assert not _known_gene_symbol({"mapping_meta": "{not json"}, {}, "P1")
    assert not _known_gene_symbol({"mapping_meta": {"candidates": [{"uniprot": "P2", "gene_name": "x"}]}}, {}, "P1")
    assert not _known_gene_symbol({}, {"gene_name": " ", "uniprot": "P1"}, "P1")


def test_ir_copies_uniprot_gene_names_only_from_an_ok_enrichment():
    from t2pw.pwml.ir import _copy_common_entity_fields

    ok = {"enrichment": {"protein": {"uniprot": {"status": "ok", "gene_names": ["entC"], "uniprot_id": "P0AEJ2"}}}}
    rec = {}
    _copy_common_entity_fields(rec, ok)
    assert rec == {"uniprot_gene_names": ["entC"], "uniprot_gene_acc": "P0AEJ2"}
    for bad in ({"status": "not_found", "gene_names": ["a"], "uniprot_id": "P1"}, {"status": "ok", "gene_names": [], "uniprot_id": "P1"}):
        rec = {}
        _copy_common_entity_fields(rec, {"enrichment": {"protein": {"uniprot": bad}}})
        assert rec == {}
