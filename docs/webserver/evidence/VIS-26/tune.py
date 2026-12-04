"""Offline tuning: recompute layout_score from stored candidate metrics under a weight table; report the auto pick.
usage: tune.py <enum.json> [key=weight ...]"""
import json, sys
sys.path.insert(0, "C:/t/vr-r2/src")
from t2pw.vision.checks import layout_metrics as LM

EYE = {  # eye pick: style (and wrap when it matters); ties list both
    "menaquinone": {"cell"}, "enterobactin": {"cell", "bands"}, "lipid-a": {"bands"}, "ceramide-sphingolipid": {"bands"},
    "chlorophyll": {"bands"}, "coenzyme-a": {"bands"}, "sour-taste": {"bands"}, "furochromone": {"cell"},
    "ent-item6": {"cell", "bands"},
}
EYE_TIER1 = {"chlorophyll"}  # eye wants the unwrapped drawing


def pick(cands, order_first=("bands", "cell", "spine")):
    best = None
    for k, q in cands.items():
        if "error" in q:
            continue
        sc = LM.layout_score(q)
        if best is None or sc < best[0]:
            best = (sc, k, q)
    return best


def main():
    data = json.load(open(sys.argv[1]))
    for kv in sys.argv[2:]:
        k, v = kv.split("=")
        LM.SCORE_W[k] = float(v)
    hits = 0
    back = 0
    for slug, cands in data.items():
        sc, k, q = pick(cands)
        st, order, t = k.split("|")
        ok = st in EYE[slug] and (slug not in EYE_TIER1 or t == "1")
        hits += ok
        back += q["backward_products"]
        print("%-22s %-14s sc=%7.2f back=%d cross=%d rbl=%d pile=%d empty=%.2f xband=%d aspect=%s  %s" % (
            slug, k, sc, q["backward_products"], q["crossings"], q["repeated_band_labels"], q["arrow_pileups"], q["empty_cell_share"],
            q["crossband"], q["aspect_ratio"], "MATCH" if ok else "no (eye %s)" % sorted(EYE[slug])))
    print("matches %d/9 backward=%d" % (hits, back))


if __name__ == "__main__":
    main()
