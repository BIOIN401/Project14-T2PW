"""One predicate for "the PWML exporter alone refused" (VIS-37), shared by ``generate`` and the web layer.

Only the exporter's own contract refusals qualify: a ``PWML_IR_*`` code or "PWML IR validation failed". Everything else the
``pwml_export`` stage reports (quarantine refusal, changed decision controls, the pre-export Stage-3 revalidation, the
required-field gate, pre-freeze canonicalization, exceptions, "review step not reached") is a refusal of the payload itself,
so no format may be built from it.
"""

from __future__ import annotations

from typing import Any, Optional

PWML_ONLY = ("PWML_IR_", "PWML IR validation failed")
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
