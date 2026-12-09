# Output Quality track: ledger

Live state of every task. The orchestrator is the only writer. One row per task in the table, updated in place;
one appended line per event in the log below. Plan: `PLAN.md`. Briefs: `briefs/`.

States: `planned` → `dispatched` → `in review` → `changes` (back to the implementer) → `approved` → `merged`.
Also `blocked` (say on what) and `held` (finished but not merged, say why). No task is cut: the product owner wants all of them done.

Integration branch: `oq/integration`, cut from `webserver/refactor` @ `49329beb`.

## Tasks

| ID | Task | Wave | Model | Depends on | State | Branch | Head | Review | Notes |
|---|---|---|---|---|---|---|---|---|---|
| OQ-01 | Land VIS-46 (empty compartment glyphs) | 0 | Haiku | | merged | oq/OQ-01-vis46 | 3ee4a6a1 | VIS-46 Opus round 2 approve with notes (its own track) | suite green on 3ee4a6a1; merged into oq/integration as 915a42f9 |
| OQ-00a | Check kit: payload vs drawing vs SBML | 0 | Sonnet | | dispatched | oq/OQ-00a-check-kit | | | |
| OQ-00b | Reference answers for the four papers | 0 | Opus | | blocked | oq/OQ-00b-reference | 2ab0f09a | | no code. Blocked on the PO: the Opus agent was stopped by the model's safeguards (`[bio]`) before writing anything; not rerouted to another model |
| OQ-02 | Stage seam (live and replay share one path) | 0 | Sonnet | | dispatched | oq/OQ-02-stage-seam | | | |
| OQ-10 | Transporter role survives mapping | A | Sonnet | | dispatched | oq/OQ-10-transporter-role | | | |
| OQ-11 | Name index: no id match to an empty record | A | Sonnet | | planned | | | | biotin drawn as glycogen; waits for a worker slot (cap five) |
| OQ-12 | No "cell" default for places and states | A | Sonnet | | planned | | | | waits for a worker slot (cap five) |
| OQ-13 | Drawing: modifiers and transporters drawn | A | Sonnet | | dispatched | oq/OQ-13-drawing-modifiers | | | |
| OQ-14 | Abbreviations resolved to full names | A | Sonnet | | planned | | | | waits for a worker slot; rebases on OQ-10 |
| OQ-30 | Extraction: whole paper, new fields | A | Sonnet | | dispatched | oq/OQ-30-extraction | | | LLM budget in brief |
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
- 2026-12-08 night, Step 0: track documents committed on `webserver/refactor` as `2ab0f09a`; `oq/integration` cut
  from that commit (not from `49329beb` as the header above says: `2ab0f09a` is `49329beb` plus the docs).
  Machine after the PO's reboot: 19.4 GB free, no heavy lock, no stray python. Server on :8800 down, left alone.
- 2026-12-08 night, OQ-01: `vis/vis46-empty-comp-glyphs-1205` @ `fbc4f785` merged `--no-ff` into `oq/OQ-01-vis46`
  as `3ee4a6a1`, clean. Suite dispatched to a Haiku runner.
- 2026-12-08 night, dispatched from `2ab0f09a`: OQ-00a, OQ-02, OQ-10, OQ-13, OQ-30 (Sonnet), OQ-00b (Opus).
  OQ-11, OQ-12, OQ-14 wait for a worker slot (cap: five code workers).
- 2026-12-08 22:24 OQ-00b blocked. The Opus agent was terminated by the model's safeguards ("flagged ...
  biology-research-adjacent work", details `[bio]`, request `req_011ChqWpY3E7vbawoNPHAbzD`) while reading the
  Rhea helpers. Worktree clean, nothing written. The orchestrator did not retry on another model and did not
  write the reference itself: a guardrail is not routed around. PO decision needed (retry on Opus in a new
  session, allow another model, or supply the reference). Consequence until then: no reference score.
- 2026-12-08 22:29 OQ-01 suite green on `3ee4a6a1`: SMOKE 511, golden 2/8/4/24, equivalence 8/14/6, vision 456
  passed 1 skipped, web 85, every `EXIT_*=0`, `BW_EXIT=0`, 0 survivors. Checked in the log by the orchestrator.
  Merged into `oq/integration` as `915a42f9`. These counts are the track's baseline for every wave gate.
