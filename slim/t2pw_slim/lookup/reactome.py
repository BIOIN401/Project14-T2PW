"""A Reactome (human) or Plant Reactome (plants) frame for a name-only run (ERRORS.md A9).

The pathway is found by name (find_pathway) in the species' event hierarchy (one call; the ContentService search is down on Plant
Reactome and answers HTTP 500). Its reactions come from the ContentService; each gives inputs, outputs, catalysts and
compartments. A compound's names and its ChEBI reference come from its own record. Same shape as lookup/kegg.py: every
step is `filled`, the db evidence names the database and the reaction id (R-HSA-..., R-ATH-...), a step the paper
already gave is joined (evidence added, the paper's status kept; a dashed database-only copy goes solid, job 66), and
nothing is ever `stated`.
A reaction whose inputs and outputs are the same molecules in two compartments is a transport.
A black box event and a set of small molecules (under the set's own name, with no ChEBI id) are steps too. A step is dashed
when no catalyst it names has a gene of the organism, when it is a black box that names none, or when its outputs hold more carbon than
its inputs. A plain reaction that names
no enzyme stays as it was.
"""
from __future__ import annotations

import re
from collections import Counter
from typing import Any, Optional

from ..build.merge import Merger, name_key
from ..build.name_join import pairs
from ..build import places as P
from ..llm.schema import Enzyme, Part, Step
from ..model import Evidence, Pathway, Place
from . import compounds as C, pathway_match as PM, sources as S
from .http import FetchError

SITES = {"Reactome": "https://reactome.org/ContentService/", "Plant Reactome": "https://plantreactome.gramene.org/ContentService/"}
NAD = re.compile(r"C21H\d+N7O1[47]P[23]")  # NAD(P)(H): a record may leave one of the pair out
MAX_STEPS = 60  # reactions of one pathway (job 29: the whole list of most pathways)
HUMAN = 9606
MAKE = re.compile(r"synthesis|formation|production")  # job 440: what a pathway that makes a molecule says (human also: metabolism)
HUMAN_MAKE = re.compile(MAKE.pattern + "|metabolism")
TURNS = ("Reaction", "BlackBoxEvent")  # the event types that turn or move molecules
IN_BRACKET = re.compile(r"\s*\[([^\]]+)\]\s*$")
GLOSS = re.compile(r"(?<!\S)\([^()]*\)(?!\S)")  # a bracket that stands alone; "(R)-mevalonate" is no gloss
PLACEHOLDER = re.compile(r"phys-ent-participant\d+")  # H10: Plant Reactome's internal entry, listed among a molecule's names


def site_for(pw: Pathway) -> Optional[str]:
    if pw.taxon and "Viridiplantae" in (pw.lineage or ""):
        return "Plant Reactome"
    return "Reactome" if pw.taxon == HUMAN else None


def goes_solid(x: Any, ev: Evidence) -> bool:
    """Job 66: the dashed step ``x``, which the pathway of the run's name also gives (``ev``), goes solid: a dashed database copy that came
    first does not hold it back. A paper's hedge holds it, and so does a database that wrote why it is "only possible" (no organism gene,
    the enzyme class, the paper states the reverse step)."""
    return x.status == "possible" and ev in x.evidence and all(e.kind == "db" and "only possible" not in (e.note or "") for e in x.evidence)


def _walk(nodes: Any):
    for n in nodes or []:
        yield n
        yield from _walk(n.get("children"))


def find_pathway(tree: list, name: str) -> Optional[dict]:
    """The pathway named exactly like the run, else the only one with the same set of words once bracketed glosses are dropped. A near
    name ("Glutathione conjugation" for "Glutathione biosynthesis") is another pathway."""
    words = lambda s: set(re.findall(r"\w+", GLOSS.sub(" ", s.casefold())))  # noqa: E731
    paths = [n for n in _walk(tree) if n.get("type") == "Pathway"]
    if exact := next((n for n in paths if n["name"].casefold() == name.casefold()), None):
        return exact
    near = {n["stId"]: n for n in paths if words(n["name"]) == words(name)}  # one pathway may sit under two parents
    return next(iter(near.values())) if len(near) == 1 else None


def find_other(f: Any, base: str, tree: list, name: str, taxon: int, site: str) -> Optional[dict]:
    """Job 440: the pathway under another name. One that says the run's words and a source ("from methionine"), else the one
    that makes the run's target. Two fits, or none, is None."""
    if (node := PM.find_like(tree, name, _walk)) is not None:
        return node
    if not PM.MAKE.intersection(PM.toks(name)):  # "X metabolism" is no making word: the content route reads only a name that makes
        return None
    holds = PM.holder(f, base, name, taxon, site == "Reactome")
    return PM.by_content(tree, holds, HUMAN_MAKE if site == "Reactome" else MAKE, name) if holds else None


def _get(f: Any, base: str, x: Any) -> dict:
    """One record. Repeated objects come as bare ids, so each is read by id."""
    return f.get_json(base + "data/query/enhanced/" + str((x.get("stId") or x["dbId"]) if isinstance(x, dict) else x)) or {}


def small(d: dict, get: Any) -> bool:
    """A small molecule, or a set of nothing but small molecules. ``get`` reads a member's record."""
    if d.get("schemaClass") == "SimpleEntity":
        return True
    kids = (d.get("hasMember") or []) + (d.get("hasCandidate") or [])
    return str(d.get("schemaClass")).endswith("Set") and bool(kids) and all(small(get(k), get) for k in kids)


def has_gene(d: dict, get: Any) -> bool:
    """A catalyst, or a part of its complex or set, is a gene product. A placeholder (GenomeEncodedEntity) is none."""
    if isinstance(ref := d.get("referenceEntity"), dict):
        return ref.get("databaseName") != "ChEBI"
    return any(has_gene(get(x), get) for k in ("hasComponent", "hasMember", "hasCandidate") for x in d.get(k) or [])


def carbons(ents: list[dict]) -> Optional[int]:
    """The carbons of one side of a record, NAD(P)(H) left out. None when a formula is missing or has an R group."""
    n = 0
    for m in [e["formula"] or "" for e in ents]:
        if not re.fullmatch(r"(?:(?!R(?![a-z]))[A-Z][a-z]?\d*)+", m):
            return None
        n += 0 if NAD.fullmatch(m) else sum(int(x or 1) for x in re.findall(r"C(?![a-z])(\d*)", m))
    return n


def _doubt(r: dict, black_box: bool, cats: list[dict], get: Any, ins: list = (), outs: list = ()) -> str:
    """"" when the record's step may be solid, else why not. ``cats``: the catalyst records."""
    if cats and not any(c.get("speciesName") == r.get("speciesName") and has_gene(c, get) for c in cats):
        return f"none of the enzymes it names ({', '.join(c.get('displayName', '?') for c in cats)}) has a gene of the organism"
    if black_box and not cats:
        return "it is a black box record that names no enzyme"
    a, b = carbons(ins), carbons(outs)
    if a and b and b > a:  # a side with no carbon counted is one we cannot check, not proof of a gain
        return f"its outputs hold more carbon than its inputs ({b} against {a})"
    return ""


def molecule_names(names: list[str]) -> tuple[str, list[str]]:
    """(name, synonyms) of a record's name list. A database's internal entry is no name, so a short real one ("O2", "ABA")
    wins over it. In the synonyms it is replaced by the name, not removed: the joins take the first few."""
    real = [n for n in names if not PLACEHOLDER.fullmatch(n)] or names
    name = next((n for n in real if len(n) >= 5), real[0] if real else "?")
    return name, [name if PLACEHOLDER.fullmatch(n) else n for n in names[:8]]


def _entity(f: Any, base: str, x: Any) -> dict:
    """One input or output: {id, name, syns, place, chebi}. A set is named as Reactome names the set and takes no ChEBI id."""
    d = _get(f, base, x)
    names = [n for n in d.get("name") or [d.get("displayName") or ""] if n]
    ref = d.get("referenceEntity") if isinstance(d.get("referenceEntity"), dict) else {}
    names += [n for n in ref.get("name") or [] if n not in names][:4]  # ChEBI's names for the same molecule
    m = IN_BRACKET.search(d.get("displayName") or "")
    name, syns = molecule_names(names)
    return {"id": d.get("stId") or str(x), "simple": small(d, lambda k: _get(f, base, k)),
            "name": name, "syns": syns, "place": m[1] if m else None, "formula": ref.get("formula"),
            "chebi": f"CHEBI:{ref['identifier']}" if ref.get("databaseName") == "ChEBI" and ref.get("identifier") else None}


def two_molecules(a: str, b: str, record: Any) -> bool:
    """Two structures: neither a class (R group), neither the other's ChEBI acid, base or tautomer. No ChEBI entry is no proof. An entry
    that could not be fetched keeps the two apart: a join may be lost, no wrong one is made."""
    try:
        x, y = record(a), record(b)
    except FetchError:
        return True
    return bool(x and y) and x["id"] != y["id"] and not (x["is_r_group"] or y["is_r_group"]) and y["id"] not in C.family_near(
        {z["id"]: {r["id"] for r in z["relations"] if r["type"] in S.CHEBI_FAMILY_RELATIONS} for z in (x, y)}, x["id"])


def own_names(ents: list[dict], compounds: list[tuple[str, list[str]]], record: Any = lambda chebi: None) -> None:
    """A105: cut from each entry the listed names that would make it another molecule. ``compounds`` are (name, synonyms) of the
    pathway. The full name of an entry with another ChEBI id is that entry's. So is a compound whose name another entry lists and
    this one does not: this one reaches it by its own full name only. A name two molecules still list after that is neither's."""
    of: dict[str, set] = {}
    full: dict[str, set] = {}
    for e in ents:
        mine = e["chebi"] or e["id"]
        full.setdefault(name_key(e["name"]), set()).add(mine)
        for n in [e["name"], *e["syns"]]:
            of.setdefault(name_key(n), set()).add(mine)
    for e in ents:
        mine = e["chebi"] or e["id"]
        theirs = ({name_key(n) for name, syns in compounds if mine not in of.get(name_key(name), {mine}) for n in [name, *syns]}
                  - {name_key(name) for name, _ in compounds})  # a compound's own name is never lost to another's wrong synonym
        e["syns"] = [s if mine in full.get(name_key(s), {mine}) and name_key(s) not in theirs else e["name"]  # its place is kept:
                     for s in e["syns"]]  # the join below takes the first few, and a later name must not move up into them
    ids: dict[str, set] = {}
    for e, n in [(e, n) for e in ents if e["chebi"] for n in [e["name"], *e["syns"]]]:
        ids.setdefault(name_key(n), set()).add(e["chebi"])
    split = {k for k, v in ids.items() if any(a < b and two_molecules(a, b, record) for a in v for b in v)}
    for e in [e for e in ents if e["chebi"]]:
        if name_key(e["name"]) in split:  # its next name of its own
            e["name"] = next((s for s in e["syns"] if name_key(s) not in split), e["name"])
        e["syns"] = [e["name"] if name_key(s) in split else s for s in e["syns"]]


def frame(pw: Pathway, f: Any) -> dict:
    """Add the Reactome or Plant Reactome steps. Returns {} when there are none (a note says why)."""
    site = site_for(pw)
    if site is None:
        pw.note("pathway", "info", "Reactome frame: Reactome covers human and Plant Reactome covers plants; this organism is neither.")
        return {}
    try:
        return _frame(pw, f, site)
    except FetchError as e:
        pw.note("pathway", "warn", f"{site} frame: {site} could not be reached ({e}), so no step was taken from it.")
        return {}


def _frame(pw: Pathway, f: Any, site: str) -> dict:
    base = SITES[site]
    tree = f.get_json(base + f"data/eventsHierarchy/{pw.taxon}") or []
    node = find_pathway(tree, pw.name) or find_other(f, base, tree, pw.name, pw.taxon, site)
    if node is None:
        pw.note("pathway", "info", f'{site} frame: {site} has no pathway named like "{pw.name}" for taxon {pw.taxon}.')
        return {}
    events = {n["stId"]: n.get("type") for n in _walk([node]) if n.get("type") != "Pathway"}
    plain = [i for i, t in events.items() if t == "Reaction"]
    over = set(plain[MAX_STEPS:])  # black box events do not count against the cap, so no reaction makes way for one
    left = [f"{i} (a {t} event)" for i, t in events.items() if t not in TURNS] + [f"{i} (past the first {MAX_STEPS})" for i in plain[MAX_STEPS:]]
    rows = []
    get = lambda x: _get(f, base, x)  # noqa: E731

    def record(c: str) -> Optional[dict]:
        try:
            return S.chebi_compound(f, c)
        except FetchError as e:
            pw.note(c, "warn", f"{site} frame: {c} could not be read from ChEBI ({e}), so it was kept apart from molecules that share a name with it.")
            raise

    for rid in [i for i, t in events.items() if t in TURNS and i not in over]:
        r = _get(f, base, rid)
        ins, outs = ([_entity(f, base, x) for x in r.get(k) or []] for k in ("input", "output"))
        coef = {k: Counter(e["id"] for e in es) for k, es in (("in", ins), ("out", outs))}
        cats = [get(ca["physicalEntity"]) for ca in r.get("catalystActivity") or []
                if isinstance(ca, dict) and isinstance(ca.get("physicalEntity"), dict)]
        why = _doubt(r, events[rid] == "BlackBoxEvent", cats, get, ins, outs) if all(e["simple"] for e in ins + outs) else ""
        rows.append((rid, r, {e["id"]: e for e in ins}, {e["id"]: e for e in outs}, coef, cats, why))
    rows.sort(key=lambda row: bool(row[-1]))  # a record with no doubt is taken first, so it is not held back by one that has
    ents = [e for _, _, i, o, *_ in rows for e in list(i.values()) + list(o.values())]
    own_names(ents, [(c.name, c.synonyms) for c in pw.compounds], record)
    joins = [(a, b) for a, b, _ in pairs([e["name"] for e in ents] + [c.name for c in pw.compounds])]
    joins += [(e["name"], s) for e in ents for s in e["syns"][1:6]]
    m = Merger(pw, joins)
    for c in pw.compounds:
        for s in c.synonyms:
            m.comp_by_key.setdefault(m.keys.find(name_key(s)), c)
    before, skipped = {x.id for x in pw.reactions + pw.transports}, 0
    for rid, r, ins, outs, coef, cats, why in rows:
        a, b = {e["name"] for e in ins.values()}, {e["name"] for e in outs.values()}
        if not (a and b and all(e["simple"] for e in {**ins, **outs}.values())):  # a protein, complex or gene is bound or modified
            left.append(f"{rid} (not only small molecules on both sides)")
            skipped += 1
            continue
        said = (f"{site} pathway {node['stId']} ({node['name']}), reaction {rid}: {r.get('displayName', '')}"
                + "".join(f"; {e['name']} is {e['chebi']}" for e in {**ins, **outs}.values() if e["chebi"]))
        ev = Evidence(kind="db", db=site, accession=rid, note=said + (f"; {why}, so it is only possible" if why else ""))
        enz = [Enzyme(IN_BRACKET.sub("", c["displayName"])) for c in cats]
        part = lambda es, k: [Part(e["name"], float(coef[k][i]) if coef[k][i] > 1 else None) for i, e in es.items()]  # noqa: E731
        places = {e["place"] for e in list(ins.values()) + list(outs.values())} - {None}
        steps = []
        if a == b:  # the same molecules on both sides: moved, not made. One transport per direction (an antiport has two)
            pin, pout = ({e["name"]: e["place"] for e in es.values()} for es in (ins, outs))
            groups: dict[tuple, list[str]] = {}
            for n in sorted(a):
                groups.setdefault((pin[n], pout[n]), []).append(n)
            steps = [Step(kind="transport", inputs=[], outputs=[], enzymes=enz, place=None, from_place=pf, to_place=pt, cargo=names,
                          reversible=None, certainty="possible", quote="", scope="core") for (pf, pt), names in groups.items() if pf != pt]
            if not steps:
                left.append(f"{rid} (the same molecules on both sides in one place)")
                skipped += 1
                continue
        else:
            steps = [Step(kind="reaction", inputs=part(ins, "in"), outputs=part(outs, "out"), enzymes=enz,
                          place=next(iter(places)) if len(places) == 1 else None, from_place=None, to_place=None, cargo=[],
                          reversible=None, certainty="possible", quote="", scope="core")]
        for st in steps:
            old = {x.id: x.status for x in pw.reactions + pw.transports}
            m.add_step(st, ev)
            new = next((x for x in pw.reactions if x.id not in old), None)
            twin = next((x for x in pw.reactions if new and x is not new and x.place is None and new.place
                         and m._main(x.inputs) == m._main(new.inputs) and m._main(x.outputs) == m._main(new.outputs)), None)
            if twin is not None:  # the same step with no place (KEGG, or a paper that gave none): this one only adds place and evidence
                twin.place, twin.place_inferred, twin.place_from = new.place, True, f"{site} {rid}"
                twin.evidence += [e for e in new.evidence if e not in twin.evidence]
                twin.enzymes += [e for e in new.enzymes if e not in twin.enzymes]
                pw.reactions.remove(new)
            elif new is not None and new.place:  # a new step whose place only the database gave
                new.place_inferred, new.place_from = True, f"{site} {rid}"
            for x in pw.reactions + pw.transports:
                x.status = old.get(x.id, "possible" if why else "filled")  # a new step is never stated; a joined one keeps its status
                if goes_solid(x, ev):
                    x.status, x.reversible = "filled", None
                if why and ev in x.evidence:
                    if x.status == "possible":
                        pw.note(x.id, "info", f"{site} reaction {rid}: {why}, so it does not make this step solid.")
                    else:  # solid from elsewhere: build/orient.py must not read a doubt on it
                        x.evidence[x.evidence.index(ev)] = Evidence(kind="db", db=site, accession=rid, note=said)
        for e in list(ins.values()) + list(outs.values()):
            if (c := m.comp_by_key.get(m.keys.find(name_key(e["name"])))) is not None:
                c.synonyms += [s for s in e["syns"][1:5] if s != c.name and s not in c.synonyms]
    if left:
        pw.note("pathway", "info", f"{site} frame: left out: {'; '.join(left)}.")
    added = len({x.id for x in pw.reactions + pw.transports} - before)
    out = {"id": node["stId"], "name": node["name"], "site": site, "reactions": len(rows), "added": added,
           "joined": len(rows) - added - skipped, "skipped": skipped}
    pw.run[site.casefold().replace(" ", "_")] = out
    pw.note("pathway", "info", f"{site} pathway {node['stId']} ({node['name']}) gave {added} new step(s); {out['joined']} more were already "
            f"in the pathway and now cite {site} too. Every {site} step is marked with its reaction id.")
    return out


def enzyme_key(records: list[tuple[set, set]]) -> Optional[str]:
    """``records``: (molecule places, catalyst places) of each cited record. The key of the one compartment every catalyst
    names, or None: a record whose molecules give one place, two places, or a catalyst that names none."""
    keys = {P.key_for(n) for _, enzymes in records for n in enzymes}
    return next(iter(keys)) if len(keys) == 1 and all(len(mols - {None}) != 1 for mols, _ in records) else None


def own_record(step: list[set], record: list[set]) -> bool:
    """(names and ChEBI ids of the inputs, of the outputs): the record holds a molecule of each side of the step, either way round. The
    search loop may cite the record of the next reaction, whose enzyme is another one."""
    (a, b), (x, y) = step, record
    return bool(a & x and b & y or a & y and b & x)


def place_from_enzyme(pw: Pathway, f: Any) -> list[str]:
    """Job 191: a solid step still without a place takes the enzyme's compartment from the Reactome record it cites (the
    frame's or the search loop's). Runs after every other place rule, so it changes no place and none spreads from it."""
    done = []
    for r in pw.reactions:
        cited = {e.accession: e.db for e in r.evidence if e.db in SITES and (e.accession or "").startswith("R-")}
        if r.place or r.summary_of or r.status == "possible" or not cited:
            continue
        records, names, own = [], set(), []
        keys = lambda name, syns, chebi: {name_key(n) for n in [name, *syns]} | ({chebi} if chebi else set())  # noqa: E731
        step = [{k for p in ps if (c := pw.compound(p.ref)) is not None and not c.side for k in keys(c.name, c.synonyms, c.chebi)}
                for ps in (r.inputs, r.outputs)]
        try:
            for rid, db in cited.items():
                base = SITES[db]
                rec = _get(f, base, rid)
                sides = [[_entity(f, base, x) for x in rec.get(k) or []] for k in ("input", "output")]
                if not own_record(step, [{k for e in es for k in keys(e["name"], e["syns"], e["chebi"])} for es in sides]):
                    continue
                own.append((rid, db))
                cats = [_get(f, base, c["physicalEntity"]) for c in rec.get("catalystActivity") or []
                        if isinstance(c, dict) and isinstance(c.get("physicalEntity"), dict)]
                held = {m[1] if (m := IN_BRACKET.search(c.get("displayName") or "")) else None for c in cats}
                records.append(({e["place"] for es in sides for e in es}, held))
                names |= held
        except FetchError as e:
            pw.note(r.id, "info", f"Reactome did not answer, so the enzyme's place was not read: {e}")
            continue
        if (key := enzyme_key(records)) is None:
            continue
        rid, db = own[0]
        if pw.place(key) is None:
            pw.places.append(Place(key=key, name=P.display(key, min(names)), go=P.seed_go(key),
                                   evidence=[Evidence(kind="db", db=db, accession=rid, note=f"place of the enzyme in {db} {rid}")]))
        r.place, r.place_inferred, r.place_from = key, True, f"{db} {rid} (the enzyme's place)"
        pw.note(r.id, "info", f"Place from {r.place_from}: the paper gives no place for this step, and the record's molecules "
                              f"give no one place; its enzyme is in {pw.place(key).name}.")
        done.append(r.id)
    return done


def scout(pw: Pathway, f: Any, soft: Any) -> Optional[Pathway]:
    """A scratch pathway holding the KEGG and Reactome steps for the run's name, or None when the databases have none.
    Its names feed the paper search; the steps themselves are added to the real pathway in run.py stage_extract, after
    the papers, so a paper step wins a join. ``soft`` is run.py _soft. run["frame"]["steps"] counts steps per source."""
    from .kegg import frame as kegg
    s = Pathway(name=pw.name, organism=pw.organism, taxon=pw.taxon, lineage=pw.lineage)
    soft(s, "KEGG frame", lambda: kegg(s, f))
    soft(s, "Reactome frame", lambda: frame(s, f))
    soft(s, "enzyme names", lambda: _ec_names(s, f))
    steps: dict[str, int] = {}
    for r in s.reactions + s.transports:
        for db in sorted({e.db for e in r.evidence if e.db}):
            steps[db] = steps.get(db, 0) + 1
    s.run["frame"] = {"steps": steps}
    return s if steps else None


def _ec_names(s: Pathway, f: Any) -> None:
    """KEGG gives a bare EC number for most steps; the search needs the enzyme's name ("cysteine dioxygenase")."""
    from .kegg import BASE, BATCH, parse_flat
    ecs = [p.name[3:] for p in s.proteins if re.fullmatch(r"EC \d+\.[\d\-]+\.[\d\-]+\.[\dn\-]+", p.name)]
    names: dict[str, str] = {}
    for i in range(0, len(ecs), BATCH):
        for e in parse_flat(f.get_text(BASE + "get/" + "+".join("ec:" + x for x in ecs[i:i + BATCH])) or ""):
            if e.get("NAME") and e.get("ENTRY"):
                names[e["ENTRY"][0].split()[1]] = e["NAME"][0].rstrip(";").strip()
    for p in s.proteins:
        p.name = names.get(p.name[3:], p.name)
