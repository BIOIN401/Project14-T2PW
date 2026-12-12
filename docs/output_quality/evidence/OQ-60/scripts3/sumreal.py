"""sumreal.py <real60.json>...: one line per label/slug/style of the marks."""
import json
import sys

sys.stdout.reconfigure(encoding="utf-8")
for f in sys.argv[1:]:
    d = json.load(open(f, encoding="utf-8"))
    for label, slugs in d.items():
        for slug, info in slugs.items():
            print(f"[{label}] {slug}: mnp_in_dm={len(info['mnp_in_dm'])} enzyme_prov={info['enzyme_provenances']} enzymes_not_drawn={info['enzymes_not_drawn']}")
            for st, m in info["styles"].items():
                print(f"   {st:6} sc={m['selfcheck_ok']} fail={m['failures'][:2]} steps={m['steps']}/{m['transports']} dbadd={m['db_added_nodes']} coef={m['coef_lines']} "
                      f"actorMark={m['actor_marked_nodes']} infTr={m['inferred_transports']} nc={m['not_completed']} rev={m['reversible']} alt={m['alt_lines']} "
                      f"pb={m['place_marked']} mism={m['mismatch_notes']} mnpNote={len(m['mnp_note'])} badges={m['in_data_badges']}")
            print("   actor marked:", info["styles"]["auto"]["actor_marked"])
            print("   mnp note:", [x[:200] for x in info["styles"]["auto"]["mnp_note"]])
