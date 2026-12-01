"""Candidates no longer carry synonyms (they reach LLM prompts and recorded fixtures); the relaxed-fuzzy gate uses the
row's synonyms locally."""
from pathlib import Path
P = Path("C:/t/vis18/src/t2pw/mapping/map_ids.py")
s = P.read_text(encoding="utf-8")
def rep(o, n):
    global s
    assert s.count(o) == 1, o[:80]
    s = s.replace(o, n)
rep('''        synonyms = _split_synonyms(str(row.get("synonyms") or ""), max_items=60)
        if synonyms:  # VIS-18: PathBank's own names for the row, so the confirmation step can use them later
            candidate["synonyms"] = synonyms
''', '')
rep('''                    if synonyms:  # VIS-18: kept for the confirmation step
                        candidate["synonyms"] = synonyms
                    existing = by_id.get(cid)''', '''                    synonyms_by_id[cid] = synonyms  # VIS-18: for the confirmation below (not stored on the candidate)
                    existing = by_id.get(cid)''')
rep('''        by_id: Dict[int, Dict[str, Any]] = {}
        for variant_idx, variant in enumerate(variants):
            for term_idx, term in enumerate(_search_terms(variant, max_terms=5)):
                rows = self._query(
                    (
                        "SELECT id, name, short_name, hmdb_id, kegg_id, chebi_id, pubchem_cid, cas, biocyc_id, chemspider_id, drugbank_id, synonyms "''',
'''        by_id: Dict[int, Dict[str, Any]] = {}
        synonyms_by_id: Dict[int, List[str]] = {}
        for variant_idx, variant in enumerate(variants):
            for term_idx, term in enumerate(_search_terms(variant, max_terms=5)):
                rows = self._query(
                    (
                        "SELECT id, name, short_name, hmdb_id, kegg_id, chebi_id, pubchem_cid, cas, biocyc_id, chemspider_id, drugbank_id, synonyms "''')
rep('''        relaxed_ok = best_score >= 0.74 and best_score >= second + 0.03 and confirm_candidate({"name": name}, best) is not None''',
'''        relaxed_ok = best_score >= 0.74 and best_score >= second + 0.03 and confirm_candidate(
            {"name": name}, {**best, "synonyms": synonyms_by_id.get(int(best.get("pathbank_compound_id") or 0), [])}) is not None''')
P.write_text(s, encoding="utf-8")
print("ok")
