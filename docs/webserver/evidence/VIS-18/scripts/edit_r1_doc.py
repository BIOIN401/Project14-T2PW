from pathlib import Path
P = Path("C:/t/vis18/src/t2pw/mapping/compound_confirm.py")
s = P.read_text(encoding="utf-8")
start, end = s.index('"""VIS-18'), s.index('from __future__')
s = s[:start] + '''"""VIS-18: is a PathBank compound candidate CONFIRMED to be the compound a record names?

One decision, used by every route that turns an ambiguous mapping's candidate into a written compound id: the
``candidates[0]`` fallback in ``pwml/ir.py``, the PWML writer (which refuses a row's unconfirmed fallback id) and,
through the writer, both SBML exporters (``pwml/compound_id_guards.py``). A candidate is confirmed by any of:

- name: our name, either part of "long name (ABBR)", or one of our synonyms equals the candidate's name, a synonym it
  holds, or one of PathBank's own names for that id (``data/pathbank_compound_names.json.gz``, built by
  ``python -m t2pw.mapping.refresh_pathbank_names``), up to case, punctuation, Greek letters spelled out, one stereo
  descriptor only one side states, and "-ic acid" / "-ate"; for a carboxylic acid / carboxylate name also "alpha-" /
  "2-" and "keto" / "oxo"; a leading "p-" (para) / "4-"; PathBank's trailing "-P" / "-phosphate";
- the candidate's PathBank short name, under the writer's VIS-13/16 keep rule (``pathbank_short_names.json``: one of
  the row's own names, or a curated row; never ``wrong_short_name``): ``H+``, ``UDP``, ``aKG``;
- ids: a KEGG, ChEBI or HMDB id the record holds equals the candidate's id of that type;
- structure: the record's InChIKey equals the candidate's (protonation character aside);
- a reviewed row of ``data/compound_confirmations.json`` (``same``), only for the residue the rules cannot reach.
A reviewed ``different`` row refuses the candidate whatever else agrees (``menaquinone`` is a PathBank synonym of
menadione). A short name PathBank generated (``Clove 3``, ``MK``) never confirms. Nothing confirms -> no id.
Known limit (moved VIS-9 comparison): a stereo descriptor stated on one side only matches (serine -> D-serine)."""
''' + s[end:]
P.write_text(s, encoding="utf-8")
print("ok")
