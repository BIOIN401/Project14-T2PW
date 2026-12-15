"""The PWML writer: PathBank's root and nesting, its 36 sections in order, and no dangling ids."""
import xml.etree.ElementTree as ET

from t2pw_slim.pwml.profile import run_profile
from t2pw_slim.pwml.validate import validate
from t2pw_slim.pwml.writer_xml import SECTIONS

from sample import make


def _write(tmp_path):
    make().save(tmp_path / "pathway.json")
    msg = run_profile(tmp_path)
    assert "wrote pathway.pwml" in msg, msg
    return tmp_path / "pathway.pwml"


def test_structure_and_order(tmp_path):
    out = _write(tmp_path)
    root = ET.parse(out).getroot()
    assert root.tag == "super-pathway-visualization"
    pv = root.find("pathway-visualization-contexts/pathway-visualization-context/pathway-visualization")
    assert pv is not None
    tags = [c.tag for c in pv]
    assert tags[:5] == ["height", "width", "background-color", "id", "pathway"]
    assert tuple(tags[5:]) == SECTIONS
    assert pv.find("pathway/references") is not None and len(pv.find("pathway/references")) == 0


def test_validate_finds_no_problems(tmp_path):
    out = _write(tmp_path)
    assert validate(out, reference=None) == []
    assert not (tmp_path / "pwml_problems.txt").exists()


def test_validate_reports_a_dangling_id(tmp_path):
    out = _write(tmp_path)
    text = out.read_text()
    root = ET.fromstring(text.encode())
    pv = root.find("pathway-visualization-contexts/pathway-visualization-context/pathway-visualization")
    ref = next(el for el in pv.iter("compound-id") if (el.text or "").strip())
    ref.text = "999999"
    bad = tmp_path / "bad.pwml"
    ET.ElementTree(root).write(bad, encoding="utf-8", xml_declaration=True)
    problems = validate(bad, reference=None)
    assert any("999999" in p for p in problems)


def test_interaction_edge_carries_option_arrows(tmp_path):
    out = _write(tmp_path)
    root = ET.parse(out).getroot()
    ns = "{urn:pathwhiz-option}"
    flats = [e for e in root.iter("edge") if e.findtext(ns + "start_flat_arrow") == "true"]
    assert flats and flats[0].findtext(ns + "start_flat_arrow_path").startswith("M ")


def test_not_well_formed_is_a_problem(tmp_path):
    bad = tmp_path / "x.pwml"
    bad.write_text("<super-pathway-visualization><oops></super-pathway-visualization>")
    assert validate(bad, reference=None)[0].startswith("not well-formed")
