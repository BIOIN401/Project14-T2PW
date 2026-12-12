import sys
sys.path.insert(0, "C:/t/oq/OQ-00c/src")
from t2pw.curation import apply_audit_patch as A
from t2pw.pipeline import enzyme_cues as E
for verb in ("inactivates", "deactivates", "activates", "inhibits"):
    span = "DrugX %s CYP73A5." % verb
    print("span", repr(span), {fam: A._span_licenses_actor(span, "DrugX", fam) for fam in ("activation", "inhibition")})
for s in ("piperonylic acid inactivates CYP73A5", "piperonylic acid deactivates CYP73A5", "CYP73A5 binds X"):
    print("enzyme cue", repr(s), bool(E.ENZYME_EVIDENCE_CUE_RE.search(s)))
import importlib
for mod, fn in (("t2pw.vision.export_sbgn", "_rel_class"),):
    m = importlib.import_module(mod)
    f = getattr(m, fn, None)
    if f:
        for w in ("disinhibits", "derepresses", "inactivates", "deactivates", "inhibits", "activates"):
            print(mod, fn, w, f(w))
