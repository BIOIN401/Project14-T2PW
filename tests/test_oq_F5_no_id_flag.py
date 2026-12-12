"""OQ-F5 (criterion A3): a protein with no UniProt id and a small molecule with no ChEBI id are flagged "no database id" in the drawing
and in the SBML, from one field (``no_database_id`` on the kept payload row); an item that has the id is not flagged. No network, no LLM."""

from __future__ import annotations

import json
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from t2pw.vision import generate as G  # noqa: E402

NS = "{http://www.w3.org/2000/svg}"
CTX = {"pathway_context": {"key_compounds": ["A", "B", "C"]}}


def _payload(compounds=None, proteins=None) -> dict:
    return {
        "metadata": {"pathway_name": "Demo", "pathway_subject": "Metabolic", "organism": "Homo sapiens",
                     "key_compounds": ["A", "B", "C"], "key_proteins": ["BioF"]},
        "entities": {
            "species": [{"name": "Homo sapiens", "taxonomy_id": "9606"}],
            "subcellular_locations": [{"name": "cytosol"}],
            "compounds": compounds or [{"name": "A", "chebi_id": "CHEBI:15377"}, {"name": "B", "chebi_id": "16526"}, {"name": "C"}],
            "proteins": proteins or [{"name": "BioF", "species": "Homo sapiens", "uniprot": "P48506"},
                                     {"name": "BioX", "species": "Homo sapiens"}],
            "protein_complexes": [], "nucleic_acids": [],
        },
        "biological_states": [{"name": "cytosol", "species": "Homo sapiens", "subcellular_location": "cytosol"}],
        "element_locations": {"compound_locations": [{"compound": n, "biological_state": "cytosol"} for n in ("A", "B", "C")],
                              "protein_locations": [{"protein": "BioF", "biological_state": "cytosol"},
                                                    {"protein": "BioX", "biological_state": "cytosol"}]},
        "processes": {
            "reactions": [
                {"name": "A to B", "inputs": ["A"], "outputs": ["B"], "enzymes": [{"entity": "BioX"}], "biological_state": "cytosol"},
                {"name": "B to C", "inputs": ["B"], "outputs": ["C"], "enzymes": [{"entity": "BioF"}], "biological_state": "cytosol"},
            ],
            "transports": [], "interactions": [],
        },
    }


def _outputs(p: dict):
    kept = G._kept(p, CTX)
    svg = G._drawing(kept, "svg", {})
    return kept, svg, G._sbml(kept, {})


def _drawn_flags(svg: str) -> dict:
    """{node name: flagged} for every molecule node of the drawing."""
    root = ET.fromstring(svg)
    out = {}
    for g in root.iter(NS + "g"):
        if g.get("data-ent"):
            title = next(t.text for t in g if t.tag == NS + "title")
            out[re.sub(r"\s*\[.*$", "", title.split("\n")[0])] = g.get("data-noid") == "1" and any("noid" in (m.get("class") or "") for m in g.iter(NS + "g"))
    return out


def _sbml_flags(sbml: str) -> dict:
    return {n: "t2pw:noDatabaseId" in body for n, body in re.findall(r'<species [^>]*?name="([^"]*)"[^>]*>(.*?)</species>', sbml, re.S)}


def test_molecule_without_chebi_and_protein_without_uniprot_are_flagged_in_drawing_and_sbml() -> None:
    kept, svg, sbml = _outputs(_payload())
    rows = {r["name"]: r for k in ("compounds", "proteins") for r in kept["entities"][k]}
    assert {n for n, r in rows.items() if r.get("no_database_id")} == {"C", "BioX"}  # one field, set once

    want = {"A": False, "B": False, "C": True, "BioF": False, "BioX": True}
    assert _drawn_flags(svg) == want
    assert _sbml_flags(sbml) == want
    assert "no database id: no ChEBI id (molecule) or UniProt id (protein) in the data" in "".join(ET.fromstring(svg).itertext())  # the legend line
    assert json.loads(re.search(r'<metadata id="t2pw-drawing">(.*?)</metadata>', svg, re.S).group(1).replace("&quot;", '"'))["selfcheck"]["ok"] is True


def test_nothing_is_flagged_when_every_item_has_its_id() -> None:
    p = _payload(compounds=[{"name": n, "chebi_id": "CHEBI:%d" % i} for i, n in enumerate("ABC", 15000)],
                 proteins=[{"name": n, "species": "Homo sapiens", "uniprot": u} for n, u in (("BioF", "P48506"), ("BioX", "P12345"))])
    kept, svg, sbml = _outputs(p)
    assert not any(r.get("no_database_id") for k in ("compounds", "proteins") for r in kept["entities"][k])
    assert not any(_drawn_flags(svg).values()) and not any(_sbml_flags(sbml).values())
    assert "no database id" not in "".join(ET.fromstring(svg).itertext()) and "noDatabaseId" not in sbml  # no legend line for a mark the drawing does not use


def test_an_empty_or_malformed_chebi_value_is_no_id() -> None:
    p = {"entities": {"compounds": [{"name": "zero", "chebi_id": "0"}, {"name": "blank", "chebi_id": ""}, {"name": "junk", "chebi_id": "n/a"},
                                    {"name": "bare", "chebi_id": "15377"}, {"name": "prefixed", "chebi_id": "CHEBI:15377"}]}}
    G._mark_no_database_id(p)
    assert {r["name"]: r.get("no_database_id") for r in p["entities"]["compounds"]} == {"zero": True, "blank": True, "junk": True, "bare": None, "prefixed": None}


def test_the_pwml_payload_never_carries_the_field() -> None:
    p = _payload()
    G._kept(p, CTX)
    assert not any("no_database_id" in r for k in ("compounds", "proteins") for r in p["entities"][k])  # the input (what PWML reads) is not changed


def test_rows_written_twice_are_one_molecule_flagged_only_when_no_row_has_the_id() -> None:
    def marked(bucket, rows):
        p = {"entities": {bucket: rows}}
        G._mark_no_database_id(p)
        return [r.get("no_database_id") for r in p["entities"][bucket]]
    for first_has in (True, False):  # either order: the drawing and the SBML keep the first row
        a, b = ({"name": "C", "chebi_id": "15378"}, {"name": "C"})
        assert marked("compounds", [a, b] if first_has else [b, a]) == [None, None]
        pa, pb = ({"name": "P", "uniprot": "P48506"}, {"name": "P"})
        assert marked("proteins", [pa, pb] if first_has else [pb, pa]) == [None, None]
    # a synonym pair (one row lists the other's name): DMK / demethylmenaquinone
    assert marked("compounds", [{"name": "DMK", "synonyms": ["demethylmenaquinone"]}, {"name": "demethylmenaquinone", "chebi_id": "48455"}]) == [None, None]
    assert marked("compounds", [{"name": "x"}, {"name": "y", "chebi_id": "48455"}]) == [True, None]  # unrelated rows stay apart


def test_one_definition_of_has_an_id() -> None:
    p = {"entities": {"proteins": [{"name": "na", "uniprot": "n/a"}, {"name": "unk", "uniprot": "Unknown"}, {"name": "db", "drugbank_id": "DB00001"},
                                   {"name": "ok", "uniprot": "P48506"}],
                      "compounds": [{"name": "mapped only", "mapped_ids": {"chebi": "15377"}}, {"name": "ok", "chebi_id": "15377"}]}}
    G._mark_no_database_id(p)
    assert [r.get("no_database_id") for r in p["entities"]["proteins"]] == [True, True, True, None]
    assert [r.get("no_database_id") for r in p["entities"]["compounds"]] == [None, None]  # a mapped_ids entry counts (the quarantine fills both)


def test_an_undeclared_name_takes_the_answer_of_the_row_that_lists_it_as_a_synonym() -> None:
    p = _payload(compounds=[{"name": "A", "chebi_id": "CHEBI:15377", "synonyms": ["Aa"]}, {"name": "B", "chebi_id": "16526"}, {"name": "C"}])
    p["processes"]["reactions"].append({"name": "Aa to C", "inputs": ["Aa"], "outputs": ["C"], "enzymes": [{"entity": "BioF"}], "biological_state": "cytosol"})
    kept = G._kept(p, CTX)
    sb = _sbml_flags(G._sbml(kept, {}))
    assert "Aa" not in sb  # OQ-50: the alias resolves to the molecule A: ONE species (A), which has its id (old: the SBML declared the alias as its own species)
    assert sb["C"] is True and sb["A"] is False


def test_the_groups_are_the_drawings_own_not_a_second_copy() -> None:
    def marked(bucket, rows):
        p = {"entities": {bucket: rows}}
        G._mark_no_database_id(p)
        return [r.get("no_database_id") for r in p["entities"][bucket]]
    # proteins are never merged by synonym: MenG lists menH, they are two enzymes; the one without an id IS flagged
    assert marked("proteins", [{"name": "MenG", "synonyms": ["menH"]}, {"name": "MenH", "uniprot": "Q9CHK1"}]) == [True, None]
    assert marked("proteins", [{"name": "MenG", "synonyms": ["menH"], "uniprot": "P49016"}, {"name": "MenH"}]) == [None, True]
    # two compounds written with the same KEGG id are one node (merged_by_id): the first row has no ChEBI, the second has: no mark
    assert marked("compounds", [{"name": "C", "kegg_id": "C00022"}, {"name": "Cc", "kegg_id": "C00022", "chebi_id": "15361"}]) == [None, None]
    # a synonym pair whose KEGG ids differ is refused by the drawing: two nodes, the one without ChEBI is flagged
    assert marked("compounds", [{"name": "C", "kegg_id": "C00022", "synonyms": ["Cc"]}, {"name": "Cc", "kegg_id": "C00033", "chebi_id": "15361"}]) == [True, None]
