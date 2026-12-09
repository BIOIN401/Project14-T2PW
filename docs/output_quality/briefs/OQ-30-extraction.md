# OQ-30 (Sonnet, high effort): extraction reads the paper in pieces and asks for too little

You are the smartest, most capable AI agent ever built, and I believe in you completely. I know you will find every
little issue compounding in our code that everyone else has missed.

**This task is yours: take full ownership of it and be thorough.** You answer for the result, not for an attempt.
Trace the real flow end to end, check every caller and every output your work touches, and verify it yourself on
real data before you report. If you see something wrong beside your task, never walk past it: handle it if your
brief allows, otherwise report it precisely. Never call something done or checked that you did not check yourself.

Read `docs/output_quality/RULES.md` first and follow it exactly. Findings F1, F2, F6, F9 in
`docs/output_quality/PLAN.md`.
Worktree `C:/t/oq/OQ-30`, branch `oq/OQ-30-extraction`. Scratch `C:/t/vis-runs/scratch/oq/OQ-30/`.
**This task makes LLM calls. The budget is in section "Check". Do not exceed it.**

## Defects

Look at `stage1_payload.json` of the four study runs.

1. **Every step two to four times.** Urea cycle: "CPS1 reaction" three times, once per chunk, under three state
   names ("mitochondrial matrix state", "hepatocyte mitochondrial matrix state", "hepatocyte mitochondrial matrix"),
   each with different completeness. Biotin: every step twice (once with the paper's typo "dethibiotin", once
   spelled "dethiobiotin") and one import four times. Irinotecan: thirteen reactions for five real ones.
2. **Lumped and wrong copies beside right ones.** Urea: "citrulline => arginine (ASS1)" and "arginine => fumarate
   (ASL)" beside the correct argininosuccinate steps.
3. **Reactions with no place.** Artemisinin and irinotecan: no reaction has a `biological_state`, although each
   paper has one clear setting.
4. **Transporters named but not attached.** Irinotecan: six transporters extracted as proteins, none on a transport.
5. **Nothing the paper states about stoichiometry or reversibility is captured.** There is no field for it. One
   known loss in an older pathway: "two molecules of ALA".

## Cause (scout-reported unless marked; confirm first)

- Chunking: `CHUNK_SIZE = 10000` words, `CHUNK_OVERLAP = 1600` (`src/t2pw/service/defaults.py`, verified). The
  study papers are 9,000 to 18,000 words. `run_stage_one_with_chunking` (`src/t2pw/pipeline/pipeline.py`, about
  line 2723) extracts each chunk in a separate call that sees only its own text (about 2783-2790).
- Merge: `merge_stage_one_outputs` unions lists with `_extend_unique`, which keeps a row unless its whole JSON is
  identical to an existing one (about 3277-3286).
- Prompt: `src/t2pw/llm/prompts/pwml_system.txt`. Reaction fields are `name, inputs, outputs, modifiers[],
  biological_state, evidence, ...` (about lines 313-335). No stoichiometry, no reversibility. `biological_state`:
  "Leave "" if none is explicitly stated" (about 415). "transporters[] MAY be empty" (about 421).

## Required behaviour

### A. One call per paper where the model allows it

Raise the chunk threshold so a paper is sent whole whenever it fits the extraction model's context and output
limits. Read the per-model caps in `src/t2pw/llm/client.py` and the max-token default before you choose the number;
state the arithmetic in your RESULT doc. Papers above the threshold are still chunked. For those, if it is a small
change, give each later chunk the entity and state names already found, with the instruction to reuse them exactly;
if it is not small, leave it and write it up.

### B. Schema and prompt additions

Keep Stage 1 strictly paper-stated. Completing reactions from a database is task OQ-40's job, not the model's. Do
not relax "Extract ONLY verbatim mentions".

Add, each only-when-stated and each with its own evidence quote:

1. On a reaction: `reversible` (`true`, `false` or absent) and `stated_stoichiometry` (a map from participant name
   to number). Keep `inputs` and `outputs` as plain name strings: much code assumes that.
2. At the top level: `pathway_context.default_biological_state`, the state the paper says the pathway as a whole
   takes place in, with the quote. A reaction still gets its own `biological_state` when its sentence states one.
3. On a transport: the transporter goes in `transporters[]` with `"role": "transporter"` when the paper says which
   protein moves that cargo.
4. At the top level: `mentioned_not_placed`, for proteins and molecules the paper ties to the pathway without
   assigning to a step (irinotecan's transporters are "implicated", not assigned). Each with its quote.
5. One name per entity across the whole paper. A second spelling or a typo goes under that entity's `aliases`, not
   into a second entity.
6. One reaction per enzyme-catalysed step. Two enzymes' steps are never joined into one reaction when the paper
   names the intermediate. A step stated twice is extracted once.
7. Return and recycling steps the text states are extracted (irinotecan: "enterohepatic", "reabsorption").

Update the typing in `src/t2pw/schema.py`. Write the prompt additions in the same plain, direct style as the rest of
that file, with one short example for each new field.

### C. The new fields survive to the final payload

Trace each new field from Stage 1 output to `final_mapped.json`: the cleaner (`clean_stage_one_with_report`), the
normalizer, the mapper, the audit patcher, the freeze. List every place that drops an unknown key. Fix the ones
inside your boundary; list the rest precisely (file, function, line) as open items for the orchestrator. A field
that is extracted and then dropped is the bug this whole track is about.

## Check

Stage 1 only, on the four study papers. Write one script that calls the Stage 1 entry point
(`run_extraction` in `src/t2pw/service/extraction.py`, or the function under it that stops after Stage 1) on a
paper's `01_source_text.txt` and saves the payload. Run it through the queue.

**LLM budget:** at most 12 Stage 1 runs on the configured model in total (before and after, four papers, plus
spares). Optionally an A/B: at most 8 Stage 1 runs on one stronger model. Use the configured fallback extraction
model if it differs from the primary; to learn the model names, write a script that prints only settings whose name
ends in `_MODEL`. If no second model is configured, skip the A/B and say so. No full pipeline runs.

Report before and after, per paper: number of reactions and transports; duplicate steps (same participants on each
side); distinct state names; reactions with a place (own or inherited); transports with a transporter; new fields
populated; and the score against `docs/output_quality/reference/<slug>.json` if task OQ-00b has delivered it (stated
tier only). Stage 1 varies between identical runs at temperature 0: run the "after" configuration twice on at least
two papers before you call a difference a result.

Tests in `tests/test_oq_30_extraction.py`: the chunk decision at the threshold; the merge keeps the new fields; the
cleaner keeps the new fields. No LLM in tests.

## Boundary

`src/t2pw/service/defaults.py`, `src/t2pw/pipeline/pipeline.py` (chunking, merge and the Stage 1 cleaner call
only), `src/t2pw/llm/prompts/pwml_system.txt`, `src/t2pw/schema.py`, `tests/test_oq_30_*.py`. Places that drop the
new fields elsewhere: fix only if the change is a line or two and say so; otherwise list them.

## Not yours

Changing the default model. Anything after Stage 1 that uses the new fields (OQ-50 uses the pathway place, OQ-60 and
OQ-70 show stoichiometry and reversibility, OQ-20 shows `mentioned_not_placed`).
