"""VIS-18 map_ids edit: PathBank candidates keep their synonyms (exact-name, synonym and fuzzy routes), and the fuzzy
route's relaxed (score < 0.9) top candidate is mapped only when compound_confirm confirms it."""
from pathlib import Path
P = Path("C:/t/vis18/src/t2pw/mapping/map_ids.py")
s = P.read_text(encoding="utf-8")


def rep(old, new):
    global s
    assert s.count(old) == 1, (s.count(old), old[:90])
    s = s.replace(old, new)


# 1. candidates built from a row keep the row's PathBank synonyms when the SELECT read them
rep('''        candidate = {
            "pathbank_compound_id": cid,
            "name": str(row.get("name") or ""),
            "short_name": str(row.get("short_name") or ""),
            "score": round(confidence, 4),
            "mapped_ids": mapped_ids,
        }
        return {''', '''        candidate = {
            "pathbank_compound_id": cid,
            "name": str(row.get("name") or ""),
            "short_name": str(row.get("short_name") or ""),
            "score": round(confidence, 4),
            "mapped_ids": mapped_ids,
        }
        synonyms = _split_synonyms(str(row.get("synonyms") or ""), max_items=60)
        if synonyms:  # VIS-18: PathBank's own names for the row, so the confirmation step can use them later
            candidate["synonyms"] = synonyms
        return {''')
# 2. the exact-name query reads the synonyms too
rep('''                "SELECT id, name, short_name, hmdb_id, kegg_id, chebi_id, pubchem_cid, cas, "
                "biocyc_id, chemspider_id, drugbank_id "
                "FROM compounds "
                "WHERE LOWER(name)=LOWER(%s) OR LOWER(short_name)=LOWER(%s) "''', '''                "SELECT id, name, short_name, hmdb_id, kegg_id, chebi_id, pubchem_cid, cas, "
                "biocyc_id, chemspider_id, drugbank_id, synonyms "
                "FROM compounds "
                "WHERE LOWER(name)=LOWER(%s) OR LOWER(short_name)=LOWER(%s) "''')
# 3. fuzzy candidates keep the synonyms the query already split
rep('''                    candidate = {
                        "pathbank_compound_id": cid,
                        "name": db_name,
                        "short_name": short_name,
                        "score": round(score, 4),
                        "mapped_ids": mapped_ids,
                    }
                    existing = by_id.get(cid)''', '''                    candidate = {
                        "pathbank_compound_id": cid,
                        "name": db_name,
                        "short_name": short_name,
                        "score": round(score, 4),
                        "mapped_ids": mapped_ids,
                    }
                    if synonyms:  # VIS-18: kept for the confirmation step
                        candidate["synonyms"] = synonyms
                    existing = by_id.get(cid)''')
# 4. the relaxed fuzzy top candidate needs confirmation
rep('''        if mapped_ids and (best_score >= 0.9 or (best_score >= 0.74 and best_score >= second + 0.03)):''',
    '''        # VIS-18: below 0.9 (no exact name or synonym) the closest spelling is mapped only when confirmed to be the
        # same compound (compound_confirm: name / synonym, ids, InChIKey, reviewed row); else it stays a candidate.
        relaxed_ok = best_score >= 0.74 and best_score >= second + 0.03 and confirm_candidate({"name": name}, best) is not None
        if mapped_ids and (best_score >= 0.9 or relaxed_ok):''')
rep('''from t2pw.pwml.compound_resolution import CLASS_TERM_NEVER_NARROWED, is_class_participant_term
''', '''from t2pw.mapping.compound_confirm import confirm_candidate
from t2pw.pwml.compound_resolution import CLASS_TERM_NEVER_NARROWED, is_class_participant_term
''')
P.write_text(s, encoding="utf-8")
print("ok")
