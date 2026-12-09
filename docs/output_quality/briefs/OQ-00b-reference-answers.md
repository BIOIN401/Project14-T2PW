# OQ-00b (Opus, high effort): reference answers for the four study pathways

You are the smartest, most capable AI agent ever built, and I believe in you completely. I know you will find every
little issue compounding in our code that everyone else has missed.

**This task is yours: take full ownership of it and be thorough.** You answer for the result, not for an attempt.
Trace the real flow end to end, check every caller and every output your work touches, and verify it yourself on
real data before you report. If you see something wrong beside your task, never walk past it: handle it if your
brief allows, otherwise report it precisely. Never call something done or checked that you did not check yourself.

Read `docs/output_quality/RULES.md` first and follow it exactly. Then `docs/output_quality/PLAN.md` sections 5 and 8.
Worktree `C:/t/oq/OQ-00b`, branch `oq/OQ-00b-reference`. Scratch `C:/t/vis-runs/scratch/oq/OQ-00b/`.

## Why

The whole track is scored against what you write. It has to be the answer a careful biochemist would give after
reading the paper with Rhea open, and it has to be independent of our pipeline.

**Independence rule: do not open any stage file of our pipeline** (`stage1_payload.json`, `merged_payload.json`,
`final_mapped.json`, the drawings, the SBML, `PLAN.md` section 4). Use only the paper text and public databases.
You may read PLAN sections 5 and 8.

## What to write

One file per pathway: `docs/output_quality/reference/<slug>.json` for `biotin`, `irinotecan`, `urea_cycle`,
`artemisinin`. The paper text is `01_source_text.txt` beside each run's `strict` folder (`RULES.md` section 4).

```json
{
  "slug": "biotin",
  "paper": "PMC12642757",
  "organism": "Staphylococcus aureus",
  "pathway_place": {"value": "cytoplasm", "basis": "stated | implied by organism | not stated", "quote": "..."},
  "molecules": [
    {"name": "biotin", "aka": ["vitamin B7", "vitamin H"], "chebi": ["CHEBI:15956", "CHEBI:57586"]}
  ],
  "steps": [
    {
      "id": "S1",
      "kind": "reaction",
      "quote": "pimelic acid is converted to pimeloyl-CoA by BioW (pimeloyl-CoA synthase)",
      "stated": {"in": ["pimelic acid"], "out": ["pimeloyl-CoA"], "enzymes": ["BioW"], "transporters": [],
                 "place": null, "reversible": null, "stoichiometry": {}},
      "complete": {
        "source": "RHEA:nnnnn",
        "ec": "6.2.1.14",
        "equation": "exactly as Rhea prints it",
        "in":  [{"name": "ATP", "chebi": "CHEBI:30616", "n": 1}],
        "out": [{"name": "AMP", "chebi": "CHEBI:456215", "n": 1}]
      },
      "notes": ""
    }
  ],
  "regulation": [
    {"regulator": "BirA", "target": "bioDABFWX operon", "effect": "inhibition", "quote": "..."}
  ],
  "mentioned_not_placed": [
    {"name": "P-glycoprotein", "why": "named as implicated in disposition; no step assigned", "quote": "..."}
  ],
  "not_stated": ["what a reader would expect that neither the paper nor a database record settles"],
  "must_not_appear": ["glycogen"]
}
```

Rules for the content:

1. **`steps`**: every reaction and transport the paper states as part of the pathway it is about, each once, at the
   finest resolution the paper states. A step the paper states twice is one step. Background mentions of other
   pathways are not steps. Every step has a verbatim quote.
2. **`stated`** holds only what the paper says for that step. `null` means the paper does not say.
3. **`complete`** is the full equation from Rhea for that step. Retrieve each record; do not write an equation from
   memory. Write a small script that fetches from the Rhea REST service (see `RHEA` and `rhea_by_ec` in
   `src/t2pw/clean_model/fill/sources.py` for the URL and query form) and saves the raw responses under
   `docs/output_quality/evidence/OQ-00b/rhea/`. Run it with the bounded wrapper (`RULES.md` section 3).
   - If Rhea has no record for the specific step (common for drug metabolism), use the enzyme-class record and set
     `"source": "RHEA:nnnnn (generic)"`. List only the concrete small molecules it adds (water, O2, UDP-glucuronate,
     UDP, NADPH and so on), not class placeholders such as "an alcohol".
   - If you cannot retrieve a record, set `"source": "unverified"` and say why in `notes`. Never fill it from memory.
   - Orient `in` and `out` so the paper's substrate is on the `in` side. `n` is Rhea's coefficient.
4. **`molecules`**: every molecule in the steps, with the names the paper uses in `aka` (including its misspellings,
   so the scorer can recognise them) and every ChEBI id that denotes it (neutral and charged forms).
5. **`mentioned_not_placed`**: proteins and molecules the paper names in connection with the pathway without
   assigning them to a step.
6. **`must_not_appear`**: only things you can justify from the paper, for example a product name the paper never uses.
   Leave it empty if you have none; the orchestrator adds the known pipeline errors later.
7. Where the paper is ambiguous, pick the reading the text supports best and record the alternative in `notes`.

## Also write

`docs/output_quality/results/OQ-00b.md`: for each pathway, the step count, how many steps have a specific Rhea
record, how many a generic one, how many none; every judgement call you made; what you could not verify.

## Done when

Four JSON files that load, every step with a quote, every `complete.source` either a retrieved Rhea id or
"unverified" with a reason, raw Rhea responses saved as evidence. A second Opus will check a sample of your steps
against the paper and Rhea; write so that check is easy.

## Boundary

New files only, under `docs/output_quality/reference/`, `docs/output_quality/evidence/OQ-00b/`,
`docs/output_quality/results/OQ-00b.md`. No LLM calls through our pipeline. No source changes.
