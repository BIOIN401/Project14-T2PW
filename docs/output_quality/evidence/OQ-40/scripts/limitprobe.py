"""Does Rhea's JSON search cap the answer when no limit is given? Water (chebi:15377) is in thousands of records."""
import sys
sys.path.insert(0, "C:/t/oq/OQ-40/src")
from t2pw.clean_model.fill.http import Throttle, UrllibFetcher
F = UrllibFetcher(throttle=Throttle(interval=1.0))
RHEA = "https://www.rhea-db.org/rhea"
for tag, params in (("no_limit", {"query": "chebi:15377", "format": "json"}),
                    ("limit_20000", {"query": "chebi:15377", "format": "json", "limit": 20000})):
    d = F.get_json(RHEA, params)
    print(tag, "results", len(d.get("results") or []), "count", d.get("count"), "keys", sorted(d))
