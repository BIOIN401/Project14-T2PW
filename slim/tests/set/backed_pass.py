"""The scoring pass of backed.py (job 430): a score that does not depend on when it ran, and the pair report.

    python tests/set/backed.py <batch>... (--prefetch | --frozen DIR) [--only ROW,ROW] [--pair BASE FIX]... [--detail out.json]

--prefetch  first pass over every batch with live requests (the slim fetcher, behind the machine's limit), then the scored
            pass on the same cache with live requests off.
--frozen    the scored pass only, on DIR (a copy of a cache folder that holds ``http/``), live requests off.
The scored pass prints one hash over every answer it read, at its end only (a row or batch hash would change with the rows before it: the
records are memoised). A request the cache cannot answer is a missed answer: counted on
its row, never a silent "cannot". A good pass misses none. Every share is printed with its unjudgeable count (backed.line).
``B`` is the backed module, so another tree's backed.py is scored by the same code (it needs judge, tally, line, covered)."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import sys
from collections import Counter
from pathlib import Path
from urllib.parse import urlencode

from t2pw_slim.lookup.cache import Cache, CachedFetcher
from t2pw_slim.lookup.http import FetchError

FROZEN_DAY = "1970-01-01"  # no stored "not found" is old enough to be asked again, whatever day the pass runs
DBS = ("KEGG ", "Rhea ", "PlantCyc ", "Reactome ", "Plant Reactome ")  # an evidence string that names a record starts so


class Frozen(Cache):
    """A cache that is only read: it remembers a hash of every answer it gave, and never stores one."""

    def __init__(self, folder: str) -> None:
        super().__init__(folder)
        self.reads: dict[str, str] = {}

    def get(self, key):
        e = super().get(key)
        if e is not None:
            self.reads[key] = hashlib.sha1(json.dumps(e.get("value"), sort_keys=True, ensure_ascii=False).encode()).hexdigest()
        return e

    def put(self, *a) -> None:
        pass

    def take(self) -> dict[str, str]:
        out, self.reads = self.reads, {}
        return out


class Offline:
    """The fetcher behind a frozen cache: no request leaves; the url is kept as a missed answer."""

    def __init__(self) -> None:
        self.missed: set[str] = set()
        self.meanwhile = None

    def _ask(self, url, params=None, headers=None):
        self.missed.add(url + ("?" + urlencode(sorted((params or {}).items())) if params else ""))

    get_json = get_text = get_bytes = _ask

    def take(self) -> set[str]:
        out, self.missed = self.missed, set()
        return out


def digest(reads: dict[str, str]) -> str:
    """One hash over (request key, answer hash), sorted."""
    return hashlib.sha1("\n".join(f"{k} {v}" for k, v in sorted(reads.items())).encode()).hexdigest()[:16]


def sides(text: str) -> frozenset:
    """A step's two sides as names, in no order: the direction does not matter."""
    f = lambda s: frozenset(re.sub(r"[^a-z0-9]+", " ", x.lower()).strip() for x in s.split(" + "))  # noqa: E731
    ins, _, outs = text.partition(" -> ")
    return frozenset({f(ins), f(outs)})


def records(s: dict) -> frozenset:
    return frozenset(e for e in s.get("evidence", []) if e.startswith(DBS))


def is_backed(s: dict) -> bool:
    return [s["a"], s["b"], s["c"]] == ["pass"] * 3


def match_steps(base: list, fix: list) -> tuple[list, list, list]:
    """Steps of the same reaction in two runs of one row: (pairs, base only, fix only). Same compound sides and same records
    first, then the same sides, then a shared record, so a renamed compound or a changed record does not read as a loss."""
    base, fix, pairs = list(base), list(fix), []
    rules = (lambda b, f: sides(b["text"]) == sides(f["text"]) and records(b) == records(f),
             lambda b, f: sides(b["text"]) == sides(f["text"]),
             lambda b, f: bool(records(b) & records(f)))
    for same in rules:
        for b in list(base):
            if (f := next((f for f in fix if same(b, f)), None)) is not None:
                base.remove(b)
                fix.remove(f)
                pairs.append((b, f))
    return pairs, base, fix


def change(base: list, fix: list) -> tuple[list, list, list]:
    """(backed steps lost or no longer backed, solid steps added, steps now backed that were not) of one row."""
    pairs, gone, new = match_steps(base, fix)
    lost = [(b, None) for b in gone if is_backed(b)] + [(b, f) for b, f in pairs if is_backed(b) and not is_backed(f)]
    return lost, new, [f for b, f in pairs if is_backed(f) and not is_backed(b)]


def line(t: Counter) -> str:
    """A share is never printed without the steps it leaves out: backed / judgeable, then unjudgeable, then all solid."""
    pct = lambda a, b: f"{a}/{b}" + (f" ({100 * a / b:.0f}%)" if b else "")  # noqa: E731
    return (f"BACKED {pct(t['backed'], t['solid'] - t['cannot'])}, unjudgeable {t['cannot']}, solid {t['solid']};"
            f" failed a {t['fail a']}, b {t['fail b']}, c {t['fail c']}"
            f" | COVERED {pct(t['held'], t['known'])}, dashed counted {pct(t['dashed'], t['known'])}")


def show(s: dict) -> str:
    return f"{s['text']} [{s['a'][0]}{s['b'][0]}{s['c'][0]}] {', '.join(sorted(records(s))) or 'no record'}"


def pair_report(B, name: str, base: dict, fix: dict, steps: bool = True) -> list[str]:
    """base, fix: {"rows": {row: steps}, "live": model calls or None, "total": Counter}, scored in one pass."""
    bt, ft = base["total"], fix["total"]
    out = [f"PAIR {name}", f"  base: {line(bt)}", f"  fix:  {line(ft)}",
           f"  backed {bt['backed']} -> {ft['backed']} ({ft['backed'] - bt['backed']:+d}); solid {bt['solid']} -> {ft['solid']}",
           f"  live model calls: base {base['live']}, fix {fix['live']}"
           + ("" if base["live"] == 0 else "  NOT A CACHE-REPLAY PAIR (base made live model calls)")]
    for row in sorted(set(base["rows"]) | set(fix["rows"]), key=lambda r: (len(r), r)) if steps else ():  # a hold run: totals only
        lost, new, gained = change(base["rows"].get(row, []), fix["rows"].get(row, []))
        out += [f"  {row} LOST unbacked solid: {show(b)}" for b in match_steps(base["rows"].get(row, []), fix["rows"].get(row, []))[1] if not is_backed(b)]
        out += [f"  {row} LOST backed: {show(b)}" + (f" -> now [{f['a'][0]}{f['b'][0]}{f['c'][0]}]" if f else " -> absent") for b, f in lost]
        out += [f"  {row} ADDED solid: {show(s)}" for s in new]
        out += [f"  {row} now backed: {show(s)}" for s in gained]
    return out


def run_rows(B, batch: Path, rec, maps: list, hold: bool, only: set, pull=lambda: ({}, set())) -> list[dict]:
    """Score every row of one batch. ``pull`` gives (answers read, missed urls) since its last call."""
    listed = [r for m in [*maps, "C:/t/fast/pb36_map.csv"] for r in csv.DictReader(open(m, encoding="utf-8"))]
    pb = {r["n"]: r for r in listed}  # pb36 is read last: its hold rows stay hold whatever --map says
    held = {r["n"] for r in listed if r["set"] == "hold"}
    sets = {r["key"]: r for r in csv.DictReader((B.HERE / "set.csv").open(encoding="utf-8"))}
    out = []
    for d in sorted((batch / "runs").iterdir(), key=lambda p: (len(p.name), p.name)):
        n = B.row_number(d.name)
        if (n in held) != hold or not (d / "pathway.json").exists() or only and n not in only:
            continue
        r = {"row": d.name, "why": B.unscored(d), "steps": [], "t": Counter(), "err": "", "reads": {}, "missed": set(), "live": None}
        s = d / "summary.json"
        if s.exists():
            r["live"] = (json.loads(s.read_text(encoding="utf-8")).get("llm", {}).get("use") or {}).get("live_calls")
        out.append(r)
        if r["why"]:
            continue
        mine = sets.get(d.name[2:], {}).get("pathbank") if d.name.startswith("s_") else None
        gf = B.HERE.parent / "gold" / f"{mine}.json" if mine else None
        if pb.get(n, {}).get("pw"):
            gf = Path("C:/t/fast/pbgold") / f"{pb[n]['pw']}.json"
        gold = json.loads(gf.read_text(encoding="utf-8")) if gf else None
        r["pw"] = json.loads((d / "pathway.json").read_text(encoding="utf-8"))
        try:
            r["steps"] = B.judge(r["pw"], rec, gold)
            r["t"] = B.tally(r["steps"])
            if gold:
                r["t"]["held"], r["t"]["dashed"], r["t"]["known"] = B.covered(r["pw"], gold)
        except FetchError as e:
            r["err"] = str(e)
        r["reads"], r["missed"] = pull()
    return out


def cli(B, argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("batch", nargs="+")
    ap.add_argument("--map", action="append", help="n,pw,set CSV (default: fresh24, dev24 in C:/t/fast)")
    ap.add_argument("--hold", action="store_true", help="score only the held-out rows, totals only")
    ap.add_argument("--detail", help="write every step's verdicts to this JSON file (not with --hold)")
    ap.add_argument("--only", help="comma list of row numbers to score")
    ap.add_argument("--pair", nargs=2, action="append", metavar=("BASE", "FIX"), default=[], help="two of the batches, read as a pair")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--prefetch", action="store_true", help="live requests first, then the scored pass with none")
    g.add_argument("--frozen", metavar="DIR", help="live requests off, answers from DIR/http")
    a = ap.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8")
    maps = a.map or [f"C:/t/fast/{m}_map.csv" for m in ("fresh24", "dev24")]
    only = set(a.only.split(",")) if a.only else set()
    batches = [Path(b) for b in a.batch]
    cache = a.frozen or os.environ.get("SLIM_CACHE_DIR") or str(B.SLIM / ".cache")
    if a.prefetch:
        live = B.fetcher(cache, B.UrllibFetcher(B.Throttle(), timeout=90))  # Rhea can take 40 s
        failed = 0
        for b in batches:
            for r in run_rows(B, b, B.Records(live), maps, a.hold, only):
                failed += bool(r["err"])
                if r["err"] and not a.hold:  # a hold run names no row
                    print(f"prefetch {r['row']}: {r['err'][:150]}")
        print(f"PREFETCH done: {live.requests} live requests, {live.hits} cache hits, {failed} rows failed, cache {cache}")
    fz, off = Frozen(str(cache).rstrip("/\\") + "/http"), Offline()
    rec, reads, missed, done = B.Records(CachedFetcher(off, fz, FROZEN_DAY)), {}, 0, {}
    pull = lambda: (fz.take(), off.take())  # noqa: E731
    say = lambda m: None if a.hold else print(m)  # noqa: E731  (a hold run names no row)
    print(f"SCORED PASS mode={'prefetch' if a.prefetch else 'frozen'} cache={cache} live requests 0 (refused)")
    for b in batches:
        rows = run_rows(B, b, rec, maps, a.hold, only, pull)
        total, apart, shut, miss, rd = Counter(), [], 0, 0, {}
        for r in rows:
            rd.update(r["reads"])
            miss += len(r["missed"])
            if r["why"]:
                shut += r["why"] == B.SHUT
                apart.append(f"{r['row']} ({r['why']})")
                say(f"{r['row']}: {r['why']}")
            elif r["err"]:
                apart.append(f"{r['row']} (missed answer)")
                say(f"{r['row']}: NOT SCORED, missed {len(r['missed'])}: {r['err'][:100]}")
            else:
                total += r["t"]
                say(f"{r['row']}: {line(r['t'])} | missed {len(r['missed'])}")
        scored = [r for r in rows if not r["why"] and not r["err"]]
        live_calls = None if any(r["live"] is None for r in scored) else sum(r["live"] for r in scored)
        done[str(b)] = {"rows": {r["row"]: r["steps"] for r in scored}, "live": live_calls, "total": total}
        reads.update(rd)
        missed += miss
        print(f"ALL {b} ({'hold, ' if a.hold else ''}{len(scored)} rows scored, {len(apart)} not, missed {miss}): {line(total)}")
        if apart:
            print(f"not scored, listed apart: {len(apart) if a.hold else ', '.join(apart)}")
        if a.detail and not a.hold:
            Path(f"{a.detail}.{b.name}.json").write_text(json.dumps(
                [{"batch": str(b), "row": r["row"], "pathway": r["pw"].get("name"), "organism": r["pw"].get("organism"), **s}
                 for r in scored for s in r["steps"]], indent=1), encoding="utf-8")
    print(f"SCORED PASS end: {len(reads)} answers read, hash {digest(reads)}, missed {missed}" + ("" if not missed else "  NOT A GOOD PASS"))
    for base, fix in a.pair:
        print("\n".join(pair_report(B, f"{base} -> {fix}", done[str(Path(base))], done[str(Path(fix))], not a.hold)))
    return 0
