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


def _s(v: Any) -> Optional[str]:
    if v is None:
        return None
    s = clean(str(v), "\ufffd").strip()  # job 29b: the PDF reader already replaced control characters; this catches a model's own
    if "}" in s and "{" not in s:  # job 64: JSON punctuation a model typed into a name: "NAD+}", "x}],", "[acp}"
        s = s.rstrip("}], ")
        s += "]" * (s.count("[") - s.count("]"))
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
    joins: list = field(default_factory=list)  # job 92, search loop only: the model's links, {"to", "via", "why"}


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
    quote = _s(raw.get("quote")) or ""
    cargo = [n for n in (_cargo_name(c) for c in raw.get("cargo") or []) if n] if isinstance(raw.get("cargo"), list) else []
    ins, outs = _parts(raw.get("inputs")), _parts(raw.get("outputs"))
    cert = str(raw.get("certainty") or "stated").strip().lower()
    st = Step(kind=kind, inputs=ins, outputs=outs, enzymes=_enzymes(raw.get("enzymes")), place=_s(raw.get("place")),
              from_place=_s(raw.get("from_place")), to_place=_s(raw.get("to_place")), cargo=cargo,
              reversible=_bool(raw.get("reversible")), certainty="possible" if cert == "possible" else "stated",
              quote=quote, scope="neighbour" if str(raw.get("scope") or "").strip().lower() in {"neighbour", "neighbor"}
              else "core")
    if "joins" in raw:  # kept even when unreadable: the model was asked, and this step has no valid link
        js = raw["joins"] if isinstance(raw["joins"], list) else [raw["joins"]]
        st.joins = [{"to": str(j.get("step") or "").strip().lower()[:80], "via": (_s(j.get("compound")) or "")[:80],
                     "why": " ".join((_s(j.get("why")) or "").split())[:200]} for j in js if isinstance(j, dict)] or [{"to": "", "via": "", "why": ""}]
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
                                  quote=_s(raw.get("quote")) or "", kind=_kind(raw.get("regulator_kind"))))
    for pair in data.get("synonyms") or []:
        if isinstance(pair, list) and len(pair) >= 2 and _s(pair[0]) and _s(pair[1]):
            ex.synonyms.append((_s(pair[0]), _s(pair[1])))  # type: ignore[arg-type]
    ex.organism_in_text = _s(data.get("organism_in_text"))
    return ex


def _o(**props: Any) -> dict:
    return {"type": "object", "properties": props, "required": list(props), "additionalProperties": False}


def _arr(item: dict, n: int = 0) -> dict:
    return {"type": "array", "items": item, "minItems": n}


def _null(t: str) -> dict:
    return {"type": [t, "null"]}


def _enum(*v: str) -> dict:
    return {"type": "string", "enum": list(v)}


# The extract reply shape the prompt asks for and step_from reads. A reaction has a name on each side.
_PART = _o(name={"type": "string"}, coef=_null("number"))
_ENZ = _o(name={"type": "string"}, gene=_null("string"), ec=_null("string"))
_STR = {"type": "string"}


def _step(kind: str, n: int) -> dict:
    return _o(kind=_enum(kind), inputs=_arr(_PART, n), outputs=_arr(_PART, n), enzymes=_arr(_ENZ), place=_null("string"),
              from_place=_null("string"), to_place=_null("string"), cargo=_arr(_STR), reversible=_null("boolean"),
              certainty=_enum("stated", "possible"), scope=_enum("core", "neighbour"), quote=_STR)


EXTRACT_SCHEMA = {"name": "extraction", "strict": True, "schema": _o(
    steps=_arr({"anyOf": [_step("reaction", 1), _step("transport", 0)]}),
    regulations=_arr(_o(regulator=_STR, regulator_kind=_enum("protein", "compound", "other"), target_enzyme=_null("string"),
                        target_step=_null("string"), effect=_enum("activates", "inhibits", "other"), quote=_STR)),
    synonyms=_arr(_arr(_STR)), organism_in_text=_null("string"))}
