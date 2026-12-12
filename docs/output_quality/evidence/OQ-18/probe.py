import sys, json
sys.path.insert(0, "C:/t/oq/OQ-18/src")
from t2pw.clean_model.fill.http import UrllibFetcher, FetchError
from t2pw.clean_model.fill import sources as S
f = UrllibFetcher(retries=2, timeout=20.0)
for n in ("80630", "8988", "15346", "1146900", "105985", "161315", "85986", "149482"):
    try:
        i = S.chebi_compound(f, n)
    except FetchError as e:
        print(n, "FETCHERROR"); continue
    if not i:
        print(n, "NOT FOUND (404)"); continue
    print(n, "|", i["name"], "|", i["formula"], "| kegg", i["xrefs"]["kegg_compound"], "| hmdb", i["xrefs"]["hmdb"], "| nsyn", len(i["synonyms"]), "| rel", [(r["type"], r["id"]) for r in i["relations"]][:4])
