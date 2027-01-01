"""Quote organism check (job 35, ERRORS.md A21): a step the paper states about ANOTHER organism needs the target organism to have it too.

A quoted step is `stated`, and none of the organism gates (kegg.py, kegg_split.py, kegg_promote.py, agent_tools.organism_reason) looks at it. A review of the
shikimate pathway gave 34 bacterial, fungal and other-plant steps to Arabidopsis (job 34, causes C1 and C2). The product owner's rule:
- a quote from a paper (or a passage) about the target organism keeps today's behaviour, the paper wins;
- any other quote stays solid only when the same reaction is confirmed in the target organism (lookup/quote_confirm.py: evidence already on the step,
  a KEGG gene for its EC or orthologs, a KEGG reaction found by its compounds that has one, a reviewed UniProt entry of the right taxon, or, for a
  reaction with no EC and no ortholog, the organism's own KEGG map). The species of the paper and what confirmed it go on the paper evidence of the
  quote that decided;
- when it is not confirmed the step becomes `possible` (dashed, left out of the SBML), with a note that says why. Nothing is dropped.
Which organism a quote is about is lookup/quote_judge.py. Afterwards, a demotion is followed through (``follow``): a summary step of a chain that now
holds a possible step shows itself again, and a KEGG connect or promote step that only a demoted step supported goes back to possible.
A lookup that fails leaves the step solid, with a warn note and an `unknown` check, and is counted as `unchecked`.
Transports and summary steps are not looked at.

Job 129 (``kegg_lines``, after the check above): a solid paper step with no database record gets one KEGG line when one KEGG reaction is
the step and the organism has a gene for it (quote_confirm.one_reaction), so the job 126 rule (build/scope.py) keeps it. A step the model
called a neighbour gets none: scope.py and off_route.py would read the line as a pathway record, and a KEGG reaction names no pathway.

Job 175: when a solid step in the same place already holds that reaction and all of this step's molecules, this step is that one again
and joins it (``holder``), so one reaction is not solid twice. When the two steps' EC numbers
share none, this step is another enzyme's: it neither joins nor gets the line.
"""
from __future__ import annotations

import dataclasses
from typing import Any, Optional

from ..build.rejoin import _absorb, _place_ok, other_enzyme
from ..model import Evidence, Pathway, Reaction
from .http import FetchError
from .kegg import MAX_GENES, organism_code
from .quote_confirm import confirm, ec_reaction, one_reaction
from .quote_judge import census, judge, target_terms, passage, species  # noqa: F401  (the tests and ERRORS.md name these here)

# job 136: a database that was not reached never reads as "nothing found". pw.run["databases"] keys of those that find or confirm steps
STEP_KEYS = {"kegg": "KEGG", "rhea": "Rhea", "uniprot": "UniProt", "chebi": "ChEBI", "reactome": "Reactome", "ncbi_taxonomy": "NCBI"}
UNREACHED = "Not every database was reached"


def down(pw: Pathway, database: str, why: Any) -> None:
    pw.run.setdefault("databases", {})[database.casefold()] = f"not reached: {why}"


def not_checked(pw: Pathway, database: str, what: str, why: Any) -> None:
    """One warning for a stage that a database did not answer."""
    down(pw, database, why)
    pw.note("pathway", "warn", f"{what} could not be checked, {database} was not reached: {why}")


def step_missed(pw: Pathway, sid: str) -> tuple[list[str], str]:
    """(the databases not reached for step ``sid``, the sentences that say so). Rhea leaves an unknown check (lookup/rhea.py); a step
    Rhea was never asked about may lack an id because ChEBI or UniProt left one (lookup/compounds.py, proteins.py)."""
    lost = [("KEGG", sid in pw.run.get("kegg_unchecked", [])),
            ("Rhea", any(c.about == sid and c.name == "rhea_lookup" and c.verdict == "unknown" for c in pw.checks))]
    names = [n for n, missed in lost if missed]
    text = f"{' and '.join(names)} could not be reached, so it could not be checked there. " if names else ""
    r = next((r for r in pw.reactions if r.id == sid), None)
    if r is None or sid in pw.run.get("rhea_tried", []):
        return names, text
    mine = {("chebi_lookup", p.ref) for p in r.inputs + r.outputs} | {("uniprot_lookup", e) for e in r.enzymes}
    hit = {c.name for c in pw.checks if (c.name, c.about) in mine and c.verdict == "unknown" and c.detail.endswith("could not be reached")}
    ids = [n for n, check in (("ChEBI", "chebi_lookup"), ("UniProt", "uniprot_lookup")) if check in hit]
    if ids:
        text += f"{' and '.join(ids)} could not be reached, so it could not be asked of Rhea. "
    return names + ids, text


def unreached(pw: Pathway, f: Any) -> str:
    """The run's end line, "" when every database answered. ``f``: the run's fetcher, or None."""
    names = {STEP_KEYS[k] for k, v in (pw.run.get("databases") or {}).items() if k in STEP_KEYS and str(v).startswith("not reached")}
    names |= getattr(getattr(f, "inner", f), "missed", set())
    return f"{UNREACHED} ({', '.join(sorted(names))}), so a step that is missing or dashed is not a finding that no database has it" if names else ""


def follow(pw: Pathway, demoted: set[str], check: Any) -> dict:
    """What a demotion changes elsewhere: (a) a summary step whose chain holds a possible step no longer sums up a drawn chain, so it is
    shown again, and ``check`` (the stage's own judge and confirm) runs on it first, as it was never looked at; (b) a filled step that KEGG connect or promote added, whose every main compound is otherwise touched only by demoted steps,
    went back to possible (it bridged a step the paper no longer carries)."""
    out: dict = {"summary_shown": [], "back_to_possible": [], "demoted_again": []}
    by = pw.by_id()
    for r in pw.reactions:
        if r.summary_of and any(getattr(by.get(i), "status", "") == "possible" for i in r.summary_of):
            out["summary_shown"].append(r.id)
            pw.note(r.id, "info", f"This summary step's chain holds a step made possible by the quote organism check ({', '.join(sorted(set(r.summary_of) & demoted))}), "
                    "so it is shown as a step of its own again.")
            r.summary_of = []
            if check(r):
                out["demoted_again"].append(r.id)
    added = {x["step"] for x in (pw.run.get("kegg_promote") or {}).get("promoted", [])} | {x["step"] for x in (pw.run.get("kegg_connect") or {}).get("added", [])}
    for sid in sorted(added, key=lambda s: int(s[1:])):
        r = by.get(sid)
        if r is None or r.status != "filled":
            continue
        mains = {p.ref for p in r.inputs + r.outputs if (c := pw.compound(p.ref)) is not None and not c.side}
        touched = {c: [x for x in pw.reactions if x.id != sid and x.status == "stated" and c in {p.ref for p in x.inputs + x.outputs}] for c in mains}
        hit = {c for c in mains if any(x.id in demoted for x in pw.reactions if c in {p.ref for p in x.inputs + x.outputs})}
        if hit and all(not touched[c] for c in hit):
            r.status = "possible"
            out["back_to_possible"].append(sid)
            pw.note(sid, "warn", "Made possible: the only solid step that carried a main compound of this KEGG step was made possible by the quote organism check, so the "
                    "bridge it was added for is gone.")
    return out


def holder(pw: Pathway, r: Reaction, rid: str) -> Optional[Reaction]:
    """The solid step that ``r`` is a second copy of: it holds KEGG reaction ``rid``, its place fits, and each side of ``r`` is in the same side of it."""
    return next((x for x in pw.reactions if x is not r and x.status != "possible" and not x.summary_of
                 and any(e.db == "KEGG" and e.accession == rid for e in x.evidence) and (_place_ok(r.place, x.place) or _place_ok(x.place, r.place))
                 and all({p.ref for p in a} <= {p.ref for p in b} for a, b in ((r.inputs, x.inputs), (r.outputs, x.outputs)))), None)


def kegg_lines(pw: Pathway, f: Any, code: Optional[str]) -> list[dict]:
    """Give each solid paper step that one KEGG reaction confirms that record as `db` evidence. Returns what was added. A step whose
    lookup failed (``code`` None: KEGG did not even give the organism) goes to run["kegg_unchecked"], so the dashing says so."""
    added = []
    unchecked = pw.run["kegg_unchecked"] = []
    for r in list(pw.reactions):
        kinds = {e.kind for e in r.evidence}
        if r.status == "possible" or r.summary_of or r.rhea or r.scope == "neighbour" or "db" in kinds or "paper" not in kinds:
            continue
        if code is None:
            unchecked.append(r.id)
            continue
        try:
            rid, why, against = one_reaction(pw, f, code, r)
        except FetchError as e:
            unchecked.append(r.id)
            down(pw, "KEGG", e)
            pw.note(r.id, "warn", f"KEGG confirmation: a lookup failed ({e}), so the check against KEGG could not be made.")
            continue
        if not rid and (rid := (ko := ec_reaction(pw, f, code, r))[0]):  # job 429: no reaction by compounds, so by the step's complete EC
            if other := next((x for x in pw.reactions if x is not r and any(e.db == "KEGG" and e.accession == rid for e in x.evidence)), None):
                pw.note(r.id, "info", f"KEGG reaction {rid} (its EC number, KO {ko[1]}) is no confirmation: {other.id} already holds it.")
                added.append({"step": r.id, "reaction": rid, "refused_for": other.id})
                continue
            why, against = f"{code} has genes for its KO {ko[1]}: {', '.join(ko[2][:MAX_GENES])}", None
        twin = holder(pw, r, rid) if rid else None
        if twin and other_enzyme(pw, r, twin):
            pw.note(r.id, "info", f"KEGG reaction {rid} is no confirmation: {twin.id} holds it, and this step's enzyme is another one.")
            added.append({"step": r.id, "reaction": rid, "why": why, "against": against, "refused_for": twin.id})
        elif twin:
            pw.note(twin.id, "info", f"{r.id} was joined into this step: KEGG reaction {rid} is {r.id} too, and this step already holds it.")
            _absorb(pw, twin, r)
            added.append({"step": r.id, "reaction": rid, "why": why, "against": against, "joined_into": twin.id})
        elif rid:
            text = (f"KEGG reaction {rid} is the reaction of this paper step's EC number, found by the EC and not by the compounds (its direction was not checked), and {why}." if against is None else
                    f"KEGG reaction {rid} has this paper step's main compounds on its two sides, and {why}. " + (
                "KEGG writes it the other way round from this step: the record can only be read against its written direction." if against
                else "KEGG writes it this way round, which does not show the direction."))
            r.evidence = r.evidence + [Evidence(kind="db", db="KEGG", accession=rid, note=text)]  # a new list: evidence is shared
            pw.note(r.id, "info", "Confirmed by a database: " + text)
            added.append({"step": r.id, "reaction": rid, "why": why, "against": against})
    return added


def quote_organism(pw: Pathway, f: Any, texts: dict[str, str]) -> dict:
    """Judge every quoted step, confirm or demote the ones about another organism; always record run["quote_organism"]."""
    rec: dict = {"organism": pw.organism, "counts": {}, "steps": []}
    pw.run["quote_organism"] = rec
    pat = target_terms(pw.organism_names())
    if pat is None:
        pw.note("pathway", "info", "Quote organism check: the run has no organism, so no quoted step was checked.")
        return rec
    counts = {"quoted": 0, "target": 0, "target_by_paper": 0, "other": 0, "unknown": 0, "confirmed": 0, "demoted": 0, "unchecked": 0}
    rec["counts"] = counts
    try:
        code = organism_code(f, pw.organism)
    except FetchError as e:
        pw.note("pathway", "warn", f"Quote organism check: KEGG could not be reached ({e}), so no quoted step was checked.")
        rec["error"] = str(e)
        down(pw, "KEGG", e)
        pw.run["kegg_lines"] = kegg_lines(pw, f, None)
        return rec
    rec["organism_code"] = code
    memo: dict = {}
    titles = {p.id: p.title or "" for p in pw.papers}
    paper: dict[str, tuple] = {}  # paper id -> (the paper names other species more often than the target, the epithets it knows)
    demoted: set[str] = set()

    def step(r: Any) -> bool:
        """Judge and confirm one quoted step; True if it was made possible."""
        quotes = [(i, e) for i, e in enumerate(r.evidence) if e.kind == "paper" and e.quote]
        if r.status != "stated" or r.summary_of or not quotes:
            return False
        counts["quoted"] += 1
        try:
            verdicts = []
            for i, e in quotes:
                pid, text = e.paper or "", texts.get(e.paper or "", "")
                if pid not in paper:
                    n_t, n_o, eps = census(f, pat, titles.get(pid, ""), text, memo)
                    paper[pid] = (n_o > n_t, eps)
                kind, names = judge(f, pat, e.quote or "", text, memo, paper[pid][1])
                verdicts.append((i, e, kind, names, paper[pid][0]))
            if any(v[2] == "target" for v in verdicts):
                counts["target"] += 1
                return False
            other = next((v for v in verdicts if v[2] == "other"), None)
            if other is None and not all(v[4] for v in verdicts):
                counts["target_by_paper"] += 1  # no species named and the paper does not lean to other species: read as about the target
                return False
            i, e, _, names, _ = other or verdicts[0]  # the quote that decided
            counts["other" if other else "unknown"] += 1
            ok, how = confirm(pw, f, code, r)
        except FetchError as err:
            counts["unchecked"] += 1
            pw.note(r.id, "warn", f"Quote organism check: a lookup failed ({err}), so this quoted step was not checked and stays solid.")
            pw.add_check("quote_organism", r.id, "unknown", "KEGG, UniProt, NCBI", f"not checked: {err}")
            rec["steps"].append({"step": r.id, "result": "unchecked", "why": str(err)})
            return False
        named = ("paper species: " + ", ".join(names)) if names else "the passage names no organism, and the paper names other species more often than " + pw.organism
        if ok:
            counts["confirmed"] += 1
            text = f"quote organism: {named}; confirmed in {pw.organism}: {how}"
            pw.note(r.id, "info", f"The quote is not about {pw.organism} ({named}); the reaction is confirmed in {pw.organism}: {how}.")
            verdict, res = "pass", "confirmed"
        else:
            counts["demoted"] += 1
            r.status = "possible"
            demoted.add(r.id)
            text = f"quote organism: {named}; not confirmed in {pw.organism}: {how}"
            pw.note(r.id, "warn", f"Made possible: the quote is not about {pw.organism} ({named}) and the reaction is not confirmed in "
                    f"{pw.organism}: {how}. It stays in the data, drawn dashed, and is left out of the SBML.")
            verdict, res = "flag", "demoted"
        r.evidence[i] = dataclasses.replace(e, note="; ".join(x for x in (e.note, text) if x))  # a new object: evidence is shared
        pw.add_check("quote_organism", r.id, verdict, "KEGG, UniProt", text)
        rec["steps"].append({"step": r.id, "result": res, "judged": "other" if other else "unknown", "species": names, "how": how})
        return r.id in demoted

    for r in list(pw.reactions):
        step(r)
    if demoted:
        rec["follow"] = fo = follow(pw, demoted, step)
        while fo["demoted_again"]:  # a restored summary step was made possible too: look at what that changes
            fo = follow(pw, demoted, step)
            for k, v in fo.items():
                rec["follow"][k] += [x for x in v if x not in rec["follow"][k]]
    if code:
        pw.run["kegg_lines"] = kegg_lines(pw, f, code)
    pw.note("pathway", "info", "Quote organism check: " + ", ".join(f"{v} {k}" for k, v in counts.items()) + f" (target organism {pw.organism}"
            + (f", KEGG {code}" if code else ", no KEGG organism code") + ").")
    return rec
