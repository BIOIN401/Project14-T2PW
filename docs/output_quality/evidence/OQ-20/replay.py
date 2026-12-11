"""Replay saved runs through one tree's generate path. argv: tree out_dir slug=run_dir ... Writes <out>/<slug>.{svg,sbml,pwml,json}.
No LLM, no network. Same script for the base tree and the OQ-20 tree."""
import hashlib
import json
import os
import re
import sys
import traceback
import xml.etree.ElementTree as ET
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
tree, out = sys.argv[1], Path(sys.argv[2])
sys.path.insert(0, tree + "/src")
os.environ["T2PW_OFFLINE_CURATOR"] = "1"
out.mkdir(parents=True, exist_ok=True)

from t2pw.clean_model.builder import read_run_meta  # noqa: E402
from t2pw.vision import generate as G  # noqa: E402
from t2pw.vision.payload import big_from_run  # noqa: E402
from t2pw.vision.view import DEFAULT, view  # noqa: E402


def local(t):
    return t.rsplit("}", 1)[-1]


def sbml_facts(text):
    root = ET.fromstring(text)
    species, rxns, mods = [], [], 0
    for el in root.iter():
        if local(el.tag) == "species":
            species.append(el.get("name") or el.get("id"))
        elif local(el.tag) == "reaction":
            rxns.append(el.get("name") or el.get("id"))
        elif local(el.tag) == "modifierSpeciesReference":
            mods += 1
    return {"species": sorted(species), "reactions": sorted(rxns), "modifier_refs": mods,
            "unknown_mentions": len(re.findall(r"\bUnknown\b", text)), "sha": hashlib.sha256(text.encode()).hexdigest()[:12]}


for arg in sys.argv[3:]:
    slug, rd = arg.split("=", 1)
    info = {"slug": slug, "run": rd}
    try:
        big = big_from_run(rd)
        export, meta = G.export_options_from_run(rd), read_run_meta(rd)
        v = view(big, DEFAULT)
        info["top_keys_extra"] = sorted(k for k in v if k in ("output_recovered", "mentioned_not_placed"))
        kept = G._kept(v, export)
        dm, rep = G._dm(kept, export)
        ent = {t: sorted(r["name"] for r in dm["entities"][b]) for b, t in (("proteins", "protein"), ("protein_complexes", "complex"), ("nucleic_acids", "nucleic_acid"))}
        info["dm_entities"] = ent
        info["dm_no_database_id"] = sorted(r["name"] for b in dm["entities"].values() for r in b if r.get("no_database_id"))
        names = {r["key"]: r["name"] for b in dm["entities"].values() for r in b}
        info["dm_regulation"] = [(names[i["left"]["entity_key"]], i["interaction_type"], names[i["right"]["entity_key"]]) for i in dm["processes"]["interactions"]]
        info["dm_regulators_on_steps"] = [(r["name"], [(names[x["entity_key"]], x["role"]) for x in r["regulators"]]) for r in dm["processes"]["reactions"] if r["regulators"]]
        info["dm_enzymes"] = {r["name"]: [names[e["entity_key"]] + ":" + e["entity_type"] for e in r["enzymes"]] for r in dm["processes"]["reactions"]}
        info["dm_transporters"] = {t["name"]: [names[e["entity_key"]] for e in t["transporters"]] for t in dm["processes"]["transports"]}
        info["counts"] = {"reactions": len(dm["processes"]["reactions"]), "transports": len(dm["processes"]["transports"]), "interactions": len(dm["processes"]["interactions"]),
                          "proteins": len(dm["entities"]["proteins"]), "complexes": len(dm["entities"]["protein_complexes"]), "compounds": len(dm["entities"]["compounds"]),
                          "nucleic_acids": len(dm["entities"]["nucleic_acids"])}
        info["mentioned_not_placed"] = kept.get("mentioned_not_placed") or []
        info["interactions_skipped"] = rep.get("interactions_skipped")
        svg = G.generate(big, DEFAULT, "svg", export=export, meta=meta, run_dir=rd).decode("utf-8")
        (out / (slug + ".svg")).write_text(svg, encoding="utf-8")
        info["svg_mentions"] = {"Unknown": len(re.findall(r"\bUnknown\b", svg)), "complex": len(re.findall(r"complex", svg, re.I))}
        sb = G.generate(big, DEFAULT, "sbml", export=export, meta=meta, run_dir=rd).decode("utf-8")
        (out / (slug + ".sbml")).write_text(sb, encoding="utf-8")
        info["sbml"] = sbml_facts(sb)
        try:
            pw = G.generate(big, DEFAULT, "pwml", export=export, meta=meta, run_dir=rd)
            (out / (slug + ".pwml")).write_bytes(pw)
            info["pwml_sha"] = hashlib.sha256(pw).hexdigest()
            info["pwml_bytes"] = len(pw)
        except G.GenerateError as e:
            info["pwml_sha"] = "refused: " + " ".join(str(e).split())[:200]
    except Exception:
        info["error"] = traceback.format_exc()
    (out / (slug + ".json")).write_text(json.dumps(info, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(slug, "ERROR" if "error" in info else "ok")
