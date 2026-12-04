"""tune2.py <enum2.json> [key=weight ...] [--show slug ...]
Offline: score every candidate with layout_score + WIDE_COST*(W-3000)+ and report auto pick vs eye pick."""
import json, sys
sys.path.insert(0, "C:/t/vr-r2/src")
from t2pw.vision.checks import layout_metrics as LM
from t2pw.vision import diagram as D

EYE = {"menaquinone": {"bands"}, "enterobactin": {"cell"}, "lipid-a": {"bands"}, "ceramide-sphingolipid": {"bands"},
       "chlorophyll": {"bands"}, "coenzyme-a": {"spine"}, "sour-taste": {"bands"}, "furochromone": {"bands"},
       "ent-item6": {"cell"}}


def score(q):
    return LM.layout_score(q) + D.WIDE_COST * max(0.0, q["W"] - D.WIDE)


def main():
    args = sys.argv[2:]
    show = []
    if "--show" in args:
        i = args.index("--show"); show = args[i + 1:]; args = args[:i]
    data = json.load(open(sys.argv[1]))
    for kv in args:
        k, v = kv.split("="); LM.SCORE_W[k] = float(v)
    hits = back = cross = 0
    for slug, cands in data.items():
        ok_c = {k: q for k, q in cands.items() if "error" not in q}
        ranked = sorted(ok_c.items(), key=lambda kv: score(kv[1]))
        k, q = ranked[0]
        st = k.split("|")[0]
        ok = st in EYE[slug]
        hits += ok; back += q["backward_products"]; cross += q["crossings"]
        print("%-22s %-14s sc=%7.2f back=%d cross=%d rbl=%d pile=%d empty=%.2f xband=%d asp=%s W=%d %s" % (
            slug, k, score(q), q["backward_products"], q["crossings"], q["repeated_band_labels"], q["arrow_pileups"],
            q["empty_cell_share"], q["crossband"], q["aspect_ratio"], q["W"], "MATCH" if ok else "MISS (eye %s)" % sorted(EYE[slug])))
        if slug in show:
            for kk, qq in ranked[:12]:
                print("      %-14s sc=%7.2f back=%d cross=%d rbl=%d empty=%.2f rcap=%s asp=%s W=%d" % (
                    kk, score(qq), qq["backward_products"], qq["crossings"], qq["repeated_band_labels"], qq["empty_cell_share"],
                    qq.get("repeated_captions"), qq["aspect_ratio"], qq["W"]))
    print("matches %d/9 backward=%d crossings=%d" % (hits, back, cross))


if __name__ == "__main__":
    main()
