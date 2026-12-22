"""Validate the extraction JSON. A bad step is dropped alone, with its quote kept for a warn note.

Nothing here checks ids, organisms or scope. It only checks shape.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from ..model import clean

PROMPTS = Path(__file__).resolve().parent / "prompts"


def load_prompt(name: str) -> tuple[str, str]:
    """(version, text). The first line of each prompt file is '# prompt version: <v>'."""
    raw = (PROMPTS / f"{name}.txt").read_text(encoding="utf-8")
    first, _, rest = raw.partition("\n")
    version = first.split(":", 1)[1].strip() if first.startswith("#") and ":" in first else name
    return version, rest.lstrip("\n")


def fill(template: str, **values: str) -> str:
    """Put values into {name} slots. JSON braces in the prompt are left alone."""
    out = template
    for k, v in values.items():
        out = out.replace("{" + k + "}", str(v))
    return out


def _text(v: Any) -> Optional[str]:
    if v is None:
        return None
    s = clean(str(v), "\ufffd").strip()  # job 29b: the PDF reader already replaced control characters; this catches a model's own
    return s or None


_CLOSERS = {")": "(", "]": "[", "}": "{"}


def _s(v: Any) -> Optional[str]:
    """A name: _text without the JSON punctuation a model leaves at its end ("NAD+}", "x}],"). Only a closing bracket
    with no opener goes; "[acp}" becomes "[acp]". Quotes are read with _text, as written."""
    s = _text(v)
    while s and (s[-1] == "," or (s[-1] in _CLOSERS and s.count(s[-1]) > s.count(_CLOSERS[s[-1]]))):
        if s[-1] == "}" and s.count("[") > s.count("]"):
            return s[:-1] + "]"
        s = s[:-1].rstrip()
    return s or None


def _coef(v: Any) -> Optional[float]:
    if v is None or isinstance(v, bool):
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if f > 0 else None


def _bool(v: Any) -> Optional[bool]:
    return v if isinstance(v, bool) else None


@dataclass
class Part:
    name: str
    coef: Optional[float] = None


@dataclass
class Enzyme:
    name: str
    gene: Optional[str] = None
    ec: Optional[str] = None


@dataclass
class Step:
    kind: str
    inputs: list[Part]
    outputs: list[Part]
    enzymes: list[Enzyme]
    place: Optional[str]
    from_place: Optional[str]
    to_place: Optional[str]
    cargo: list[str]
    reversible: Optional[bool]
    certainty: str
    quote: str
    paper: str = ""   # set by extract.py
    scope: str = "core"  # "core" or "neighbour" (a step of another pathway the text also describes)
    chunk: int = 0


@dataclass
class Reg:
    regulator: str
    target_enzyme: Optional[str]
    target_step: Optional[str]
    effect: str
    quote: str
    paper: str = ""
    kind: str = ""  # "protein", "compound" or "other", as the model reads the regulator; "" when not given


@dataclass
class Extraction:
    steps: list[Step] = field(default_factory=list)
    regulations: list[Reg] = field(default_factory=list)
    synonyms: list[tuple[str, str]] = field(default_factory=list)
    organism_in_text: Optional[str] = None
    dropped: list[str] = field(default_factory=list)  # quotes (or a reason) of steps that failed validation


def _parts(raw: Any) -> list[Part]:
    out: list[Part] = []
    for x in raw if isinstance(raw, list) else []:
        if isinstance(x, str) and _s(x):
            out.append(Part(_s(x)))  # type: ignore[arg-type]
        elif isinstance(x, dict) and _s(x.get("name")):
            out.append(Part(_s(x.get("name")), _coef(x.get("coef"))))  # type: ignore[arg-type]
    return out


def _enzymes(raw: Any) -> list[Enzyme]:
    out: list[Enzyme] = []
    for x in raw if isinstance(raw, list) else []:
        if isinstance(x, str) and _s(x):
            out.append(Enzyme(_s(x)))  # type: ignore[arg-type]
        elif isinstance(x, dict) and (_s(x.get("name")) or _s(x.get("gene"))):
            out.append(Enzyme(_s(x.get("name")) or _s(x.get("gene")), _s(x.get("gene")), _s(x.get("ec"))))  # type: ignore
    return out


def _cargo_name(c: Any) -> Optional[str]:
    """Cargo is a list of names; models sometimes write {"name": ...} objects instead, like inputs."""
    if isinstance(c, dict):
        return _s(c.get("name"))
    if isinstance(c, (str, int)) and not isinstance(c, bool):
        return _s(c)
    return None


def step_from(raw: Any) -> tuple[Optional[Step], str]:
    """(step, reason). reason is '' when the step is valid."""
    if not isinstance(raw, dict):
        return None, "step is not an object"
    kind = str(raw.get("kind") or "reaction").strip().lower()
    if kind not in {"reaction", "transport"}:
        kind = "transport" if raw.get("cargo") else "reaction"
    quote = _text(raw.get("quote")) or ""
    cargo = [n for n in (_cargo_name(c) for c in raw.get("cargo") or []) if n] if isinstance(raw.get("cargo"), list) else []
    ins, outs = _parts(raw.get("inputs")), _parts(raw.get("outputs"))
    cert = str(raw.get("certainty") or "stated").strip().lower()
    st = Step(kind=kind, inputs=ins, outputs=outs, enzymes=_enzymes(raw.get("enzymes")), place=_s(raw.get("place")),
              from_place=_s(raw.get("from_place")), to_place=_s(raw.get("to_place")), cargo=cargo,
              reversible=_bool(raw.get("reversible")), certainty="possible" if cert == "possible" else "stated",
              quote=quote, scope="neighbour" if str(raw.get("scope") or "").strip().lower() in {"neighbour", "neighbor"}
              else "core")
    if kind == "reaction":
        if not ins or not outs:
            # a transport written as a reaction with the same compound on both sides is still a transport
            return None, f"reaction without an input or an output: {quote[:200]}"
    else:
        if not cargo:
            names = {p.name for p in ins} & {p.name for p in outs}
            st.cargo = sorted(names) or [p.name for p in ins or outs]
        if not st.cargo:
            return None, f"transport without cargo: {quote[:200]}"
    return st, ""


def _kind(v: Any) -> str:
    k = str(v or "").strip().lower()
    return k if k in {"protein", "compound", "other"} else ""


def parse_extraction(data: Any) -> Extraction:
    ex = Extraction()
    if not isinstance(data, dict):
        ex.dropped.append("reply was not a JSON object")
        return ex
    for raw in data.get("steps") or []:
        st, why = step_from(raw)
        if st is None:
            ex.dropped.append(why)
        else:
            ex.steps.append(st)
    for raw in data.get("regulations") or []:
        if not isinstance(raw, dict) or not _s(raw.get("regulator")):
            continue
        eff = str(raw.get("effect") or "other").strip().lower()
        ex.regulations.append(Reg(regulator=_s(raw.get("regulator")),  # type: ignore[arg-type]
                                  target_enzyme=_s(raw.get("target_enzyme")), target_step=_s(raw.get("target_step")),
                                  effect=eff if eff in {"activates", "inhibits"} else "other",
                                  quote=_text(raw.get("quote")) or "", kind=_kind(raw.get("regulator_kind"))))
    for pair in data.get("synonyms") or []:
        if isinstance(pair, list) and len(pair) >= 2 and _s(pair[0]) and _s(pair[1]):
            ex.synonyms.append((_s(pair[0]), _s(pair[1])))  # type: ignore[arg-type]
    ex.organism_in_text = _s(data.get("organism_in_text"))
    return ex
