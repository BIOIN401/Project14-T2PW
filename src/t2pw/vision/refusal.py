"""One predicate for "the PWML exporter alone refused" (VIS-37), shared by ``generate`` and the web layer.

Qualifying: a ``PWML_IR_*`` code, "PWML IR validation failed", "PWML required-field gate failed" and the strict-database
quarantine stop (F6). Everything else the ``pwml_export`` stage reports (changed decision controls, the pre-export Stage-3
revalidation, pre-freeze canonicalization, hard-gate, exceptions, "review step not reached") is a refusal of the payload itself,
so no format may be built from it.
"""

from __future__ import annotations

import re
from typing import Any, Optional

# F6 (PO ruling 2026-12-04, PWML is no longer a deliverable): the exporter's own contract (IR codes), its required-field gate and the
# strict-database quarantine decision judge the PWML file, not the payload. generate() re-runs the quarantine on the payload itself
# (non-strict) and refuses every format if that refuses, so a strict-only refusal still leaves a checked payload for drawing and SBML.
PWML_ONLY = ("PWML_IR_", "PWML IR validation failed", "PWML required-field gate failed", "PWML export stopped by the quarantine boundary")
_LEAD = "PWML export failed:"  # the service layer's prefix on the exporter's own message


def pwml_only_refusal(message: Optional[str]) -> bool:
    msg = " ".join(str(message or "").split())
    if msg.startswith(_LEAD):
        msg = msg[len(_LEAD):].lstrip()
    return msg.startswith(PWML_ONLY)


def pwml_only_result(res: Any) -> bool:
    """A job result that failed at the PWML export stage with a PWML-only refusal."""
    return (isinstance(res, dict) and res.get("status") == "fail" and res.get("stage") == "pwml_export"
            and pwml_only_refusal(res.get("message"))) or pwml_only_diagnostic(res)


# F6 (review S5): a run the pipeline stopped at the post-pipeline stage ("diagnostic_only", reason strict_technical_gates_blocked_export) whose
# blocking gates are ALL "a protein or generated complex has no UniProt/DrugBank identifier or no species" refused only the PathWhiz file: the
# drawing and the SBML do not need those fields (the output view keeps such a protein and marks it). Any other blocking gate (a protein with no
# link, an unknown modifier, a registry or type error, a missing gate report, a wrapper in the wrong bucket) judges the pathway itself.
_PWML_GATE = re.compile(r"gate\.(protein_.+_is_missing_(a_uniprot|species).*|generated_protein_complex_(?!wrapper_).+)")


def pwml_only_diagnostic(res: Any) -> bool:
    rs = res.get("release_status") if isinstance(res, dict) else None
    codes = res.get("issue_codes") if isinstance(res, dict) else None
    return (isinstance(rs, dict) and rs.get("status") == "diagnostic_only" and list(rs.get("reasons") or []) == ["strict_technical_gates_blocked_export"]
            and res.get("stage") == "post_pipeline" and isinstance(codes, list) and bool(codes)
            and all(isinstance(c, str) and _PWML_GATE.fullmatch(c) for c in codes))
