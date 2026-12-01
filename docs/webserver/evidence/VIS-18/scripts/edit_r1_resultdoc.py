from pathlib import Path
P = Path("C:/t/vis18/docs/webserver/results/VIS-18.md")
s = P.read_text(encoding="utf-8")
ev = Path("C:/t/vis18-work/ev")
i = s.index("## 8. Open questions (product owner)")
s = s[:i] + "## 8. Open questions (product owner)\n\n" + (ev / "r1_oq.md").read_text(encoding="utf-8").strip() + "\n\n" \
    + (ev / "r1_section.md").read_text(encoding="utf-8").strip() + "\n"
old = "Code commits `80106dce`, `a6ce97de`, `20fe6d41`, `6d88b968` (text only)."
assert s.count(old) == 1
s = s.replace(old, old + " Review round 1: `0b01c5df` (section 9).")
old = "Working files `C:/t/vis18-work/`. Evidence\n`docs/webserver/evidence/VIS-18/`.\n"
assert s.count(old) == 1
s = s.replace(old, old + """
**Review round 1 (section 9) supersedes sections 1-4 where they differ:** PathBank's synonyms now come from a data list
at export time (`data/pathbank_compound_names.json.gz`), the reviewed rows are down to 2 (phosphoribosylamine,
menaquinone), the relaxed-fuzzy gate in `map_compound` is removed (follow-up), and the final stored A/B is 21 removed
(17 wrong, 4 doubtful), 0 right lost, 0 added, 0 changed; bucket 78 / 17 / 7 -> 78 / 0 / 3.
""")
P.write_text(s, encoding="utf-8")
print("ok", s.count("## "))
