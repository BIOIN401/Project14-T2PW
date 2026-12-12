"""One predicate for "the PWML exporter alone refused" (VIS-37), shared by ``generate`` and the web layer.

Qualifying: a ``PWML_IR_*`` code, "PWML IR validation failed", "PWML required-field gate failed" and the strict-database
quarantine stop (F6). Everything else the ``pwml_export`` stage reports (changed decision controls, the pre-export Stage-3
revalidation, pre-freeze canonicalization, hard-gate, exceptions, "review step not reached") is a refusal of the payload itself,
so no format may be built from it.
"""

from __future__ import annotations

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
            and pwml_only_refusal(res.get("message")))
