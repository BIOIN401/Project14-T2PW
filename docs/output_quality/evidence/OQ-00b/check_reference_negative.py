"""Negative tests for check_reference.py (OQ-00b fix rounds 1 and 2; the last seven cases are round 2).

Each case copies one reference file, injects one defect of the kinds the first review found (extra top-level key, note text in a name or place,
several links in one regulation entry, a molecule with no `molecules` entry, a wrong Rhea side or coefficient, a bad from_rhea_only flag, ...), runs
check_file on the copy and requires the check to fail with the expected message. Exit 0 = every defect was caught.

Run:  python -I check_reference_negative.py
"""
import copy
import importlib.util
import json
import pathlib
import sys
import tempfile

sys.stdout.reconfigure(encoding="utf-8")
HERE = pathlib.Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("check_reference", HERE / "check_reference.py")
cr = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cr)
REF = cr.REF
TMP = pathlib.Path(tempfile.mkdtemp(prefix="oq00b_neg_"))
cr.REF = TMP


def st(d, sid):
    return next(s for s in d["steps"] if s["id"] == sid)


def swap_s1(d):
    c = st(d, "S1")["complete"]
    c["in"], c["out"] = c["out"][:1] + c["in"][1:], c["in"][:1] + c["out"][1:]


CASES = [
    ("urea_cycle", "extra top-level key secondary_steps", lambda d: d.update({"secondary_steps": []}), "key 'secondary_steps'"),
    ("irinotecan", "regulation target with a step note", lambda d: d["regulation"][0].update({"target": "CYP3A (CPT-11 to APC, step I3)"}), "not a plain name"),
    ("urea_cycle", "two regulators in one entry", lambda d: d["regulation"][14].update({"regulator": "Sp1 and CREB"}), "more than one name"),
    ("urea_cycle", "tetrahydrobiopterin has no molecules entry", lambda d: d.update({"molecules": [m for m in d["molecules"] if m["name"] != "tetrahydrobiopterin"]}), "no molecules entry"),
    ("urea_cycle", "count inside a name", lambda d: st(d, "U2")["stated"].update({"in": ["ammonia", "bicarbonate", "2 ATP"]}), "not a plain name"),
    ("biotin", "in and out swapped against the Rhea record", swap_s1, "wrong side"),
    ("biotin", "wrong coefficient", lambda d: st(d, "S5")["complete"]["in"][2].update({"n": 1}), "but the record has"),
    ("irinotecan", "qualifier inside a place", lambda d: st(d, "I1")["stated"].update({"place": "liver and intestine (CES expressed in both)"}), "not a plain name"),
    ("urea_cycle", "prose in an effect", lambda d: d["regulation"][1].update({"effect": "activation (deacetylation at K55 and K287)"}), "not in ["),
    ("biotin", "from_rhea_only missing on a Rhea-only molecule", lambda d: [m.pop("from_rhea_only", None) for m in d["molecules"] if m["name"] == "coenzyme A"], "from_rhea_only"),
    ("biotin", "from_rhea_only on a paper-named molecule", lambda d: [m.update({"from_rhea_only": True}) for m in d["molecules"] if m["name"] == "biotin"], "from_rhea_only"),
    ("irinotecan", "generic record without class_match", lambda d: st(d, "I3")["complete"].pop("class_match"), "class_match"),
    ("biotin", "non_molecules out of step with the names", lambda d: d["non_molecules"].pop(), "non_molecules"),
    ("biotin", "quote not in the paper", lambda d: st(d, "S1").update({"quote": "pimelic acid is not converted by anything"}), "quote not in paper"),
    ("biotin", "quoted passage in a note not in the paper", lambda d: st(d, "S1").update({"notes": "x 'a quoted passage that the paper certainly does not contain' y"}), "quoted passage in a note"),
    ("biotin", "ChEBI id with no saved record", lambda d: d["molecules"][0]["chebi"].append("CHEBI:99999999"), "no saved ChEBI record"),
    ("biotin", "several proteins in one mentioned entry", lambda d: d["mentioned_not_placed"].append({"name": "BioC, BioH", "why": "x", "quote": "BioX may also act as an acyl carrier protein involved in the synthesis of pimeloyl-CoA"}), "not a plain name"),
    ("urea_cycle", "duplicate regulation link", lambda d: d["regulation"].append(copy.deepcopy(d["regulation"][0])), "duplicate link"),
    ("biotin", "a stated name with no molecules entry", lambda d: st(d, "S2")["stated"].update({"in": ["pimeloyl-CoA", "somethingnew"]}), "no molecules entry"),
    # fix round 2: alias lists, orphan molecules, an alias that rests on the AI-generated description
    ("biotin", "alias that is not in the paper", lambda d: d["proteins"][0]["aka"].append("BioQ9z"), "does not occur in the paper text"),
    ("urea_cycle", "step enzyme without a proteins entry", lambda d: d.update({"proteins": [p for p in d["proteins"] if p["name"] != "OTC"]}), "has no proteins entry"),
    ("urea_cycle", "orphan molecule (guanidinoacetate in no step)", lambda d: d["molecules"].append({"name": "guanidinoacetate", "aka": ["guanidinoacetate"], "chebi": ["CHEBI:16344"], "from_rhea_only": True}), "(orphan)"),
    ("urea_cycle", "non_proteins out of step with non_molecules", lambda d: d["non_proteins"].pop(), "non_proteins"),
    ("irinotecan", "alias taken only from the AI-generated description (BES)", lambda d: next(p for p in d["proteins"] if p["name"] == "butyrylcholinesterase")["aka"].append("BES"), "does not occur in the paper text"),
    ("biotin", "protein role that does not match the step list", lambda d: d["proteins"][5].update({"role": "enzyme"}), "is a step transporter"),
    ("urea_cycle", "target_step naming a step that does not exist (last urea regulation entry)", lambda d: d["regulation"][-1].update({"target_step": ["U99"]}), "target_step must be a non-empty list of step ids"),
]

missed = 0
for slug, label, mutate, expect in CASES:
    d = json.loads((REF / f"{slug}.json").read_text(encoding="utf-8"))
    mutate(d)
    (TMP / f"{slug}.json").write_text(json.dumps(d, ensure_ascii=False), encoding="utf-8")
    cr.fails.clear()
    cr.check_file(slug, cr.PAPERS[slug])
    hit = [f for f in cr.fails if expect in f]
    print(("CAUGHT " if hit else "MISSED ") + f"{slug:11s} {label}  [{len(cr.fails)} failure(s)]")
    missed += 0 if hit else 1
print(f"\n{len(CASES) - missed} of {len(CASES)} injected defects caught")
sys.exit(1 if missed else 0)
