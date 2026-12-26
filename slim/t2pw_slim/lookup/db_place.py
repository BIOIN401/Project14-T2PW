"""Job 6 (ERRORS.md F2): a step the paper gives no place gets the one compartment its enzymes sit in, per UniProt.

Order of sources for a step's place: the paper, then the stated steps on either side (build/place_infer.py), then this.
Only a step with no place is touched, so a paper place (or a neighbour place) is never overwritten. The enzymes'
UniProt "SUBCELLULAR LOCATION" values go through build/places.py; the place is set only when one_place() reads one known
compartment from them. Two or more places, or a value places.py does not know, give a note and no place; an entry's bare
"Membrane" beside a known compartment is not counted.
The step is marked place_inferred (so the drawing shows its "place" badge and the checks flag it as not stated by
the paper) and place_from = "UniProt <accession>".

The step gets no evidence line (jobs 85 and 94): UniProt is a source for the place, not for the step, and database evidence
on a step is read as "a database holds this step" (checks/off_route.py).

Job 85: when no enzyme of the step has an accession but the step's EC numbers are known (the step's own, or an
enzyme's from a source rhea_ec.ec_source trusts), the reviewed UniProt entries of those ECs in the organism (strains
included) are asked. The place is set only when every one of them states a location and one_place() reads one
compartment from all of them; an entry with no location may be the isoform that sits elsewhere.
Job 110: an entry that states no location is read by its GO component terms (go_places, ec_go), and place_from says so.
A GO request that fails leaves a note on the step and nothing else.
Every stated location read for a step (not a GO term) is also kept in run["uniprot_places"], so no neighbour's place is
spread against it (build/place_infer.py).
Job 178: a solid step this stage cannot place gets one note that says why (a later stage may still place it).
Job 190: record() keeps every recorded place of a step still without one, as data, for the drawing. It chooses none.
"""
from __future__ import annotations

from typing import Any

from ..build import places as P
from ..build.rejoin import INSIDE
from ..model import Evidence, Pathway, Place
from . import sources as S
from .http import FetchError
from .quote_confirm import FULL_EC
from .rhea_ec import ec_source

CUT = 500  # UniProt's largest page; a full one may be cut, so it decides nothing
NAMED = 5  # accessions written into a note or place_from


def _values(entry: Any) -> list[str]:
    return [x["location"]["value"] for c in (entry or {}).get("comments") or []
            if c.get("commentType") == "SUBCELLULAR LOCATION"
            for x in c.get("subcellularLocations") or []
            if isinstance(x.get("location"), dict) and x["location"].get("value")]


def locations(f: Any, accession: str) -> list[str]:
    return _values(f.get_json(f"{S.UNIPROT}/{accession}.json", {"fields": "cc_subcellular_location"}))


def go_components(d: Any) -> list[str]:
    """An entry's GO cellular component terms that are neither electronic (IEA) nor a sequence model's prediction (ISM).
    A complex is no compartment, and "extracellular exosome" is a by-catch of proteomics."""
    xs = [{q["key"]: q["value"] for q in x.get("properties") or []} for x in (d or {}).get("uniProtKBCrossReferences") or []]
    return [t[2:] for x in xs if (t := x.get("GoTerm", "")).startswith("C:") and not x.get("GoEvidenceType", "IEA").startswith(("IEA", "ISM"))
            and "complex" not in t and t != "C:extracellular exosome"]


def go_places(f: Any, accession: str) -> list[str]:
    """For an entry that states no location (job 110). The full entry is sources.uniprot_entry's request, often cached."""
    return go_components(f.get_json(f"{S.UNIPROT}/{accession}.json"))


def ec_entries(f: Any, ec: str, taxon: int, field: str = "cc_subcellular_location",
               read: Any = _values) -> dict[str, list[str]] | None:
    """{accession: location values} of the reviewed entries with this EC in the organism, or None for a cut answer."""
    d = f.get_json(f"{S.UNIPROT}/search", {"query": f"ec:{ec} AND taxonomy_id:{taxon} AND reviewed:true",
                                           "fields": f"accession,{field}", "format": "json", "size": CUT})
    rows = (d or {}).get("results") or []
    return None if len(rows) >= CUT else {r["primaryAccession"]: read(r) for r in rows}


def ec_go(f: Any, ec: str, taxon: int) -> dict[str, list[str]]:
    """{accession: GO component terms} of the same entries, in one request."""
    return ec_entries(f, ec, taxon, "go_c", go_components) or {}


def joined(answers: list[dict[str, list[str]] | None]) -> dict[str, list[str]]:
    """The entries of a step's ECs as one dict, or {} when they cannot decide: a cut answer, or an entry with no location."""
    if any(a is None for a in answers):
        return {}
    entries = {acc: values for a in answers for acc, values in a.items()}
    return entries if all(entries.values()) else {}


def step_ecs(pw: Pathway, r: Any) -> list[str]:
    """The step's complete EC numbers: its own, and its enzymes' from a source that can be trusted."""
    own = [e for x in r.enzymes if (p := pw.protein(x)) and ec_source(p) for e in p.ec]
    return [e for e in dict.fromkeys(list(r.ec) + own) if FULL_EC.fullmatch(e)]


def _named(accs: list[str]) -> str:
    more = len(accs) - NAMED
    return ", ".join(accs[:NAMED]) + (f" and {more} more" if more > 0 else "")


def _key(value: str) -> str:
    """The place key of one UniProt value, which is written broad to exact: "Cytoplasm, cytosol",
    "Plastid, chloroplast membrane". The most exact part places.py knows wins."""
    first, *rest = value.split(", ")
    return next((k for p in (value, *reversed(rest), first) if (k := P.key_for(p)) in P.KNOWN), P.key_for(value) or "")


def one_place(enzymes: list[list[str]]) -> str | None:
    """The one compartment the enzymes' UniProt values (one list each) name, or None. A place inside another listed one
    is that one. An enzyme annotated in cytosol and nucleus counts as cytosol (small molecules pass the nuclear pore);
    one enzyme in the nucleus only and another in the cytosol are two places."""
    keys: set[str] = set()
    for values in enzymes:
        own = {_key(v) for v in values}
        if own & set(P.KNOWN):
            own.discard("membrane")  # job 108: a bare "Membrane" beside a compartment does not say which membrane
        keys |= own - {"nucleus"} if "cytosol" in own else own
    keys = {k for k in keys if INSIDE.get(k) not in keys}
    return next(iter(keys)) if len(keys) == 1 and keys <= set(P.KNOWN) else None


def why_none(taxon: Any, ecs: list[str], answers: list[dict[str, list[str]] | None], named: bool) -> str:
    """Why a step with no accessioned enzyme got nothing to read. ``answers`` as ec_entries() gives them, one per EC."""
    if not ecs:
        return ("no enzyme of the step has a UniProt accession or a complete EC number that can be trusted" if named
                else "the step names no enzyme and no complete EC number")
    if not taxon:
        return "the organism has no taxon id, so no enzyme could be looked up"
    of = f"EC {', '.join(ecs)}"
    if any(a is None for a in answers):
        return f"UniProt has too many reviewed entries of {of} to read them all"
    entries = {acc: values for a in answers for acc, values in a.items()}
    if not entries:
        return f"UniProt has no reviewed entry of {of} in this organism"
    stated = [values for values in entries.values() if values]
    if stated and one_place(stated) is None:
        return (f"the UniProt reviewed entries of {of} that state a location do not give one known compartment: "
                + ", ".join(sorted({v for values in stated for v in values})))
    silent = [acc for acc, values in entries.items() if not values]
    return f"UniProt states no location for {len(silent)} of {len(entries)} reviewed entries of {of} ({_named(silent)})"


def _keep(pw: Pathway, rid: str, values: list[list[str]]) -> None:
    if keys := sorted({_key(v) for own in values for v in own}):
        pw.run.setdefault("uniprot_places", {})[rid] = keys


def fill(pw: Pathway, f: Any) -> list[str]:
    """Set place on the placeless steps it can, and return their ids. FetchError goes up to the caller's soft stage."""
    seen: dict[str, list[str]] = {}
    by_ec: dict[str, dict[str, list[str]] | None] = {}
    done: list[str] = []
    asked: dict[str, Any] = {}  # job 110: GO answers by what was asked; a failure is kept too, so it is asked once

    def go(r: Any, what: str, call: Any, *args: Any) -> Any:
        if what not in asked:
            try:
                asked[what] = call(f, *args)
            except FetchError as e:  # an extra question: no answer costs no stated place
                asked[what] = e
        if not isinstance(asked[what], FetchError):
            return asked[what]
        pw.note(r.id, "info", f"UniProt did not answer for the GO terms of {what}, so they were not read: {asked[what]}")
        return None

    def unplaced(r: Any, why: str) -> None:
        pw.note(r.id, "info", f"No place from UniProt: {why}.")

    for r in pw.reactions:
        if r.place or r.summary_of or r.status == "possible":
            continue
        accs = list(dict.fromkeys(p.uniprot for e in r.enzymes if (p := pw.protein(e)) and p.uniprot))
        if accs:
            for a in accs:
                if a not in seen:
                    seen[a] = locations(f, a)
            values = [seen[a] for a in accs]
            _keep(pw, r.id, values)
            src = next((a for a in accs if seen[a]), accs[0])
            who, origin = f"UniProt {_named(accs)}", f"UniProt {src}"
            if not any(values):  # only when no enzyme states one, so a stated location is never outvoted by a GO term
                values = [go(r, a, go_places, a) or [] for a in accs]
                src = next((a for a, v in zip(accs, values) if v), accs[0])
                who, origin = f"{who} (GO component)", f"UniProt {src} (GO component)"
        elif pw.taxon and (ecs := step_ecs(pw, r)):
            for e in ecs:
                if e not in by_ec:
                    by_ec[e] = ec_entries(f, e, pw.taxon)
            _keep(pw, r.id, [own for e in ecs for own in (by_ec[e] or {}).values()])
            answers, how = [by_ec[e] for e in ecs], ""
            stated = [v for a in answers if a for v in a.values() if v]
            if not joined(answers) and None not in answers and (not stated or one_place(stated)):  # not already two places
                how = ", GO component"
                answers = [{acc: v or (go(r, f"EC {e}", ec_go, e, pw.taxon) or {}).get(acc, []) for acc, v in a.items()}
                           for e, a in zip(ecs, answers)]
            if not (entries := joined(answers)):
                unplaced(r, why_none(pw.taxon, ecs, answers, True))
                continue
            values, src = list(entries.values()), next(iter(entries))
            who = origin = f"UniProt reviewed entries of EC {', '.join(ecs)} ({_named(list(entries))}{how})"
        else:
            unplaced(r, why_none(pw.taxon, step_ecs(pw, r), [], bool(r.enzymes)))
            continue
        locs = [v for own in values for v in own]
        if not locs:
            unplaced(r, f"UniProt states no subcellular location for {_named(accs)}")
            continue
        key = one_place(values)
        if key is None:
            pw.note(r.id, "info", f"{who} gives these places: {', '.join(dict.fromkeys(locs))}. "
                                  "They are not one known compartment, so no place was set.")
            continue
        if pw.place(key) is None:
            pw.places.append(Place(key=key, name=P.display(key, key), go=P.seed_go(key),
                                   evidence=[Evidence(kind="db", db="UniProt", accession=src,
                                                      note=f"place from {origin}")]))
        r.place, r.place_inferred, r.place_from = key, True, origin
        pw.note(r.id, "info", f"Place from {origin}: the paper gives no place for this step; the enzyme is "
                              f"annotated in {P.display(key, key)}.")
        done.append(r.id)
    return done


def record(pw: Pathway, f: Any) -> None:
    """Job 190: on each solid step with no place, what each enzyme entry records (the same entries and GO rule as fill()).
    A lookup that fails, or a cut EC answer, costs its own entries only, and a failure is noted on the step."""
    def ask(call: Any, *args: Any) -> Any:
        try:
            return call(f, *args)
        except FetchError as e:
            pw.note(r.id, "info", f"UniProt did not answer, so the recorded places of this step may be incomplete: {e}")
            return None

    for r in pw.reactions:
        r.recorded_places = []
        if r.place or r.summary_of or r.status == "possible":
            continue
        rows: dict[str, tuple[str, str, list[str]]] = {}  # accession -> (protein id or "" for an EC entry, source, values)
        if ids := {p.uniprot: e for e in r.enzymes if (p := pw.protein(e)) and p.uniprot}:
            rows = {a: (e, "UniProt", ask(locations, a) or []) for a, e in ids.items()}
            if not any(values for _, _, values in rows.values()):
                rows = {a: (e, "GO", ask(go_places, a) or []) for a, e in ids.items()}
        elif pw.taxon and (ecs := step_ecs(pw, r)):
            answers = [ask(ec_entries, e, pw.taxon) for e in ecs]
            stated = [v for a in answers if a for v in a.values() if v]
            open_ = not stated or one_place(stated)  # as in fill(): GO is not asked where the entries already disagree
            for e, a in zip(ecs, answers):
                go = (ask(ec_go, e, pw.taxon) if open_ and a and not all(a.values()) else None) or {}
                rows.update({acc: ("", "UniProt", v) if v else ("", "GO", go.get(acc, [])) for acc, v in (a or {}).items()})
        r.recorded_places = [{"enzyme": e, "accession": acc, "source": source, "places": values}
                             for acc, (e, source, values) in rows.items() if values]


def place_names(recorded: list[dict]) -> list[list[str]]:
    """[[place, source]] of a step's recorded places, each place once: the known name, else the database's own words.
    "GO" marks a place only GO component terms give."""
    out: dict[str, list[str]] = {}
    for x in recorded:
        for value in x["places"]:
            key = _key(value)
            name = P.KNOWN[key][0] if key in P.KNOWN else value
            row = out.setdefault(name.casefold(), [name, x["source"]])
            if x["source"] == "UniProt":
                row[1] = "UniProt"
    return list(out.values())
