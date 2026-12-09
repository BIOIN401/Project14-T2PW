# Output Quality track: ledger

Live state of every task. The orchestrator is the only writer. One row per task in the table, updated in place;
one appended line per event in the log below. Plan: `PLAN.md`. Briefs: `briefs/`.

States: `planned` → `dispatched` → `in review` → `changes` (back to the implementer) → `approved` → `merged`.
Also `blocked` (say on what) and `held` (finished but not merged, say why). No task is cut: the product owner wants all of them done.

Integration branch: `oq/integration`, cut from `webserver/refactor` @ `49329beb`.

## Tasks

| ID | Task | Wave | Model | Depends on | State | Branch | Head | Review | Notes |
|---|---|---|---|---|---|---|---|---|---|
| OQ-01 | Land VIS-46 (empty compartment glyphs) | 0 | Haiku | | planned | | | | |
| OQ-00a | Check kit: payload vs drawing vs SBML | 0 | Sonnet | | planned | | | | |
| OQ-00b | Reference answers for the four papers | 0 | Opus | | planned | | | | no code |
| OQ-02 | Stage seam (live and replay share one path) | 0 | Sonnet | | planned | | | | |
| OQ-10 | Transporter role survives mapping | A | Sonnet | | planned | | | | |
| OQ-11 | Name index: no id match to an empty record | A | Sonnet | | planned | | | | biotin drawn as glycogen |
| OQ-12 | No "cell" default for places and states | A | Sonnet | | planned | | | | |
| OQ-13 | Drawing: modifiers and transporters drawn | A | Sonnet | | planned | | | | |
| OQ-14 | Abbreviations resolved to full names | A | Sonnet | | planned | | | | |
| OQ-30 | Extraction: whole paper, new fields | A | Sonnet | | planned | | | | LLM budget in brief |
| OQ-40 | Reaction anchoring and completion (Rhea) | B | Sonnet | OQ-02 | planned | | | | gate: zero wrong additions |
| OQ-41 | Consolidate duplicate and lumped steps | B | Sonnet | OQ-40 | planned | | | | |
| OQ-20 | Output path gets its own keep rules | B | Sonnet | OQ-02 | planned | | | | |
| OQ-50 | One model: identity, name, place | B | Sonnet | OQ-02, OQ-12, OQ-20 | planned | | | | |
| OQ-42 | Close compartment gaps (inferred transport) | C | Sonnet | OQ-41, OQ-50 | planned | | | | |
| OQ-60 | Drawing shows everything the model holds | C | Sonnet | OQ-41, OQ-50 | planned | | | | |
| OQ-70 | SBML says everything the drawing shows | C | Sonnet | OQ-41, OQ-50 | planned | | | | |
| OQ-61 | Cycle drawn as a ring | C | Sonnet | OQ-60 | planned | | | | |
| OQ-80 | Four live runs and the final output set | D | Haiku | all merged | planned | | | | |
| OQ-81 | Independent assessment | D | Opus | OQ-80 | planned | | | | |
| OQ-82 | Morning report | D | orchestrator | OQ-81 | planned | | | | |

## Acceptance numbers

Filled by the orchestrator from the kit's `summary.md`, one row per label (`oq-base` first).

| Label | Tree | Pathway | Payload vs drawing | Drawing vs SBML | Wrong additions | Reference steps found | Known defects still caught |
|---|---|---|---|---|---|---|---|

## Log

Appended, newest last: `<time> <ID> <event> <sha or path>`.

- 2026-12-08 track opened by the product owner in chat (decisions D-OQ1 to D-OQ4 in `PLAN.md`). Plan, rules,
  orchestrator prompt and briefs written. Nothing dispatched.
