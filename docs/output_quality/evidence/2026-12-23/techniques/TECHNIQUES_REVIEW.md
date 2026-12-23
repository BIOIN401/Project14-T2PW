# Retrieval and agent techniques worth adding to T2PW, ranked

Written 2026-12-23. No pipeline code changed, no model calls, no OpenRouter spend. Everything here was judged
against the loop as it stands on `slim/loop` at 50587c50 (`slim/RULES.md`, `slim/ERRORS.md` A22 to A78,
`docs/output_quality/evidence/2026-12-21/HANDOFF.md`, `2026-12-22/HANDOFF.md`).

Where it stands today: on names it has not seen, about 51% of solid steps are backed and about 35% of the known
steps are covered. The largest single loss is scope (reactions of a neighbouring pathway drawn inside the one
asked for, A69, A72, A54), then steps on databases we do not read (A56: 191 of 371 misses).

## The short version

| # | What | What it fixes | Evidence | Build |
|---|---|---|---|---|
| 1 | **MetaCyc pathway membership as a scope reason**, from the offline ModelSEED dump | scope: a fourth kind of "it belongs here", independent of KEGG map titles | measured here: 40 of 79 on-pathway steps get a matching curated pathway record, 7 of 29 neighbours do | small: a loader plus one reason in `build/scope.py` |
| 2 | **Native tool calling and a JSON schema** on the model we already pay for | the loop's own plumbing: unreadable replies, name typos, "the reply was no tool call" | OpenRouter lists `tools` and `structured_outputs` for gemma-4-31b on nearly every provider; constrained decoding takes schema validity from 78.6-92.9% to 100% in small models | small: `llm/client.py` and the agent reply shape |
| 3 | **Compound identity by structure skeleton** | one compound stored as several (A42, A51), which costs found steps and draws a step twice | ModelSEED groups the alpha, beta and open forms of glucose 6-phosphate under one InChIKey skeleton; 2,565 skeletons hold more than one of its compounds | small, and it must flag rather than merge |
| 4 | **Keep the draft-centric loop as it is** | nothing; this is a "do not rebuild" | TTD-DR (Google, 2025) makes the same choice, an evolving draft steering retrieval, and beats plan-then-search agents | none |
| 5 | **Passage search instead of paper fetching** (Semantic Scholar snippets / Asta) | the 19 blocked PMIDs and the abstract-only rows | free key, 1 request a second; returns passages from the open-access corpus | medium: one more tool in `agent_tools.py` |
| 6 | **Europe PMC annotations** for compounds and genes per paper | ranking papers, and candidate sentences for the quote check | free, Apache 2.0, 8 article ids a call, gives section, exact text, prefix and suffix | medium |
| 7 | **Rhea bulk files instead of live REST** | Rhea answered in about 39 s a query and eats the 900 s per-run budget (A77) | Rhea publishes `rhea2ec.tsv`, `rhea2uniprot_sprot.tsv`, `rhea2go.tsv`, `rhea2xrefs.tsv`, RDF and SMILES, no key, "all data freely available" | medium: a cache loader |
| - | **Do not build: a graph-RAG layer** | - | GraphRAG underperforms plain RAG on fact retrieval (13.4% lower on Natural Questions in the cited study) at about 2.3x the latency; our retrieval is already id-keyed database lookup, not text similarity | - |
| - | **Do not build: a second model that verifies steps** | - | the field's working use of LLMs is flagging for code or human review, not deciding (Human2: 16,277 of 26,246 gene-reaction pairs came back inconclusive, the 2,195 flagged ones were read by hand) | - |
| - | **Do not build: any "take the whole matched pathway" backbone** | - | measured here: name-matched MetaCyc pathways give 60 to 71 gold steps for 329 to 765 other reactions over the 32 rows, the same trap as A47, A52, A53 and A57 | - |

**Build next: number 1.** It is the only candidate that attacks scope with a curated record rather than a
heuristic, it costs nothing to run, and it can be measured on saved runs before any paid run.

**Do not build the graph-RAG layer or the verifier model.** Both cost tokens per run and neither addresses
scope or coverage. The measured plan in `MISSED_STEPS_OPTIONS.md` is still the better use of the next day.

## 1. MetaCyc pathway membership as a scope reason

Today a step belongs when it has the subject compound, cites a KEGG module or own map or a Reactome record of
this pathway, is a paper step not marked as another pathway's, or chains to one of those (`build/scope.py`).
KEGG map titles are the weak point: A43, A47 and A60 are all "the title does not match the name", and a GO
process holds side reactions (A72).

MetaCyc states reaction membership directly, and the ModelSEED biochemistry dump ships it as a flat file:
`Biochemistry/Aliases/Unique_ModelSEED_Reaction_Pathways.txt` has 121,445 rows (105,802 MetaCyc, 15,642 KEGG),
and `Unique_ModelSEED_Reaction_Aliases.txt` keys them to 70,828 Rhea ids and 14,637 KEGG reaction ids. So for a
Rhea id the loop's `go`, `rhea` or `reactome` tool returned, we can ask offline: which curated pathways hold
this reaction, and is one of them the pathway we were asked for.

### What I measured

Labelled data: `labelled_steps.csv`, the 108 UniProt-derived Rhea steps that the cloud session read by hand on
branch `claude/clever-ride-x3wrxy` (verdicts `on`, `gold missed step`, `off`). 79 belong, 29 are a neighbour's.

| rule | on-pathway steps backed | neighbour steps backed |
|---|---|---|
| any shared subject word between the run name and a curated pathway name | 40 of 79 | 7 of 29 |
| the curated pathway's own subject words are inside the run's name | 28 of 79 | 5 of 29 |

Both come out near 85% precision as a positive reason. Four of the seven false positives are row 120
(Lipopolysaccharide Biosynthesis III): MetaCyc's pathway is the un-numbered "Lipopolysaccharide Biosynthesis",
so the L-Ara4N steps are inside it even though PathBank's variant III leaves them out. That is a real
disagreement between two curated sources, not a bug.

It is **not** a gate. Among the steps the dump covers at all, "covered but no name match" is 13 on-pathway
against 12 neighbours: a coin flip. So the rule may add a reason, never remove one. That fits rule 9.

Run it with `python3 -I scope_test.py` (output in `scope_loose.out` and `scope_tight.out`).

### What it would take

A loader for two files (8.4 MB plus 9.1 MB, cached as a dict), one `_curated` branch in `build/scope.py`, and
the dump under `data/`. No network, no key, no rate limit. Licence: the ModelSEED data is CC-BY; MetaCyc's own
terms in that repository's LICENSE grant a royalty-free licence to use, modify and redistribute the open
databases with attribution and a note of changes. The same file also carries 15,642 KEGG-sourced rows, and
KEGG's terms are the restrictive ones, so use the MetaCyc rows only and say so.

### What I cannot judge from here

Whether it raises BACKED and COVERED on a real run. The fair test is a replay over the saved runs: how many
solid steps gain this reason, and how many that job 88 dashes come back. That needs the laptop's run folders.

## 2. Native tool calling and a JSON schema

`llm/agent.py` says "No native tool calling: the model is gemma on OpenRouter", and `llm/client.py` sends
`response_format: {"type": "json_object"}` with a local repair pass and one re-ask. OpenRouter's endpoint
listing for `google/gemma-4-31b-it` now shows `tools`, `tool_choice` and `structured_outputs` supported by KT,
CoreWeave, Featherless, Inworld, NextBit, ModelRun, Chutes and others, and `supports_tool_choice` true for
function calling. The model also has a 262K context on most providers, against the 12,000-word chunk the
pipeline splits papers at.

A measured benchmark of small models (0.6B to 4B, three families, 14 tasks) found constrained decoding takes
schema validity from 78.6-92.9% to 100%, and that it fixes type errors but not reasoning errors. So this buys
the plumbing, not the biology: the A46 name typos (`NAD+}`), the `MAX_BAD` replies that were no tool call, and
the repair code in `llm/schema.py`. Keep every check: a schema-valid step is still an unchecked claim.

Two cautions. The gain is only reliability, so it does not move BACKED or COVERED by itself. And provider
routing matters: pin the providers that support it, or keep today's path as the fallback, because one that
does not support `structured_outputs` would refuse the call.

## 3. Compound identity by structure skeleton

A42's known cost is that glucose 6-phosphate is stored as four compounds, so row 4 loses a gold step; A51
counted 28 repeated solid steps from split compounds, and job 70 was not merged because joining by name merged
ACP with malonyl-ACP and could bridge D and L forms.

The first block of an InChIKey is the connectivity skeleton, so it groups anomers and the open form and
ignores charge: ModelSEED's cpd00079 (D-glucose 6-phosphate), cpd00863 (beta) and cpd19006 (alpha) all carry
`NBSCHQHZLSJFNQ-...`. Across its 91,416 compounds, 30,405 have an InChIKey and 2,565 skeletons hold more than
one compound.

The skeleton is a **candidate finder, not a merge rule**: it also groups D- and L-glucose, because stereo sits
in the second block. Use it to find the pairs, then decide with what job 77 already built (ChEBI conjugate
acids, bases and tautomers) or with the full key. That keeps A51's warning intact.

## 4. The loop's shape is right; keep it

Google's Test-Time Diffusion Deep Researcher starts from a draft, revises it with retrieval at each step, and
beats agents that plan, search and then write, because a draft keeps the global context and loses less
information along the way. That is the design job 87 shipped: one pathway file, rebuilt and rewritten each
turn, which the model sees before it chooses the next search. There is nothing to copy here except
confidence. The part of TTD-DR that does not fit is self-evolution (several variants per step, scored by a
judge), which multiplies calls per turn; with the credit nearly out, leave it alone.

## 5 to 7, briefly

- **Semantic Scholar snippet search / the Asta MCP endpoint.** Searching passages instead of fetching papers
  gets at the 19 blocked PMIDs from the other side. Free, an API key gives 1 request a second, and the
  Datasets API allows a local copy if that is ever too slow. Unknown until tried: whether the passages it
  returns name reactions well enough for the quote check.
- **Europe PMC annotations API.** Chemicals, genes and organisms per abstract or open-access full text, with
  the section, the exact text, prefix and suffix, in the W3C open annotation model, Apache 2.0, 8 article ids
  a call. Good for ranking papers before reading them and for pointing the quote check at candidate sentences.
  It gives entities, never reactions, so it cannot add a step.
- **Rhea bulk files.** `rhea2ec.tsv`, `rhea2uniprot_sprot.tsv`, `rhea2go.tsv`, `rhea2xrefs.tsv`, RDF, SMILES
  and the ChEBI pH 7.3 mapping, no key, free. A77 records Rhea at about 39 s an answer with a 900 s per-run
  budget; a cached copy removes that and the outage path with it. I could not open Rhea's own download page
  from this sandbox; the file list comes from a stored copy of it.

## What the literature says about the goal itself

Two 2026 papers set the bar for "an LLM builds a network". A benchmark in eLife had general models reconstruct
24-65% of three curated signalling networks and 64-91% of the E. coli core metabolic network, but the
resulting models predicted perturbation responses at 6-33% accuracy against 95% for the curated ones. Human2
(PNAS) used an LLM over all 26,246 gene-reaction pairs of Human1 and got 7,774 "consistent", 2,195
"inconsistent" and 16,277 inconclusive, then had people read the 2,195. MetaBench, an 8,000-case metabolomics
benchmark, found cross-database identifier grounding to be the standing weak point even with retrieval.

Read together: the model is good at proposing and bad at deciding, and identifier grounding is where the
measurable loss is. That is an argument for numbers 1 and 3 over any change that buys more model.

## Files here

| file | what |
|---|---|
| `mseed_index.py` | builds {Rhea or KEGG reaction id -> curated pathway names} from the ModelSEED dump |
| `scope_test.py` | the scope measurement above |
| `mseed_cover.py` | the backbone measurement (gold steps found against other reactions brought in) |
| `labelled_steps.csv` | the 108 hand-labelled steps, copied from branch `claude/clever-ride-x3wrxy` |
| `scope_loose.out`, `scope_tight.out`, `backbone_loose.out` | the runs of those scripts |

The scripts read the ModelSEED dump from a clone of `github.com/ModelSEED/ModelSEEDDatabase` (release of
2026-12-08) at `/home/claude/modelseed/modelseeddatabase`; set the path at the top of `mseed_index.py`.

## Limits of this review

One reader, no live run, no OpenRouter call. The labelled set is 108 steps on 24 PathBank-named rows and its
verdicts are another session's reading, not a curated answer key. The name-matching rules in the scope
measurement were written while looking at those rows, so expect a somewhat worse result on fresh names. The
32-row backbone measurement uses rows the project has tuned on, so its found counts are an upper bound.
