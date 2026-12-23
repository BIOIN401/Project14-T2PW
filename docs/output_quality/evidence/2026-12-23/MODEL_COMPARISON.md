# Claude Sonnet against Gemma in the real search loop (job 127)

Question: is Gemma the weak part? This page was started before any run of the comparison. The list below is fixed.

## Setup, the same for both models
- Code: `C:/t/frz-e093`, commit `e093d124`. Same prompts, parsing, source checks and scope rule.
- Settings: name only, no PubMed ids; at most 20 searches per pathway (as in the saved runs); temperature 0; 3 papers; RAG on; extend and verify off; PathBank's server off.
- Databases: one shared cache of database answers, so a question both models ask gets the same answer. It holds no model replies.
- Each model reads only its own replies. All replies are new: none from older runs, none from the other model.
- Gemma: `google/gemma-4-31b-it` on OpenRouter. Sonnet: one new subagent per prompt, which is given only that prompt.

Differences that cannot be removed: a subagent also carries Claude Code's own instructions and this repo's CLAUDE.md, its temperature cannot
be set, and OpenRouter's JSON mode has no counterpart there. The loop's 20 minute limit counts Gemma's waiting time and not Sonnet's.

## Pathways
Rows 1 and 2 were named by Angad. Rows 3 to 10 are the next eight of all other fresh24 and dev24 rows after one shuffle with seed 20261223. No hold rows.

| # | Row | Pathway | Organism |
|---|---|---|---|
| 1 | fresh24/204 | Pterine Biosynthesis | Homo sapiens |
| 2 | dev24/120 | Lipopolysaccharide Biosynthesis III | Escherichia coli |
| 3 | fresh24/210 | Threonine and 2-Oxobutanoate Degradation | Homo sapiens |
| 4 | dev24/114 | O-Antigen Building Blocks Biosynthesis | Escherichia coli |
| 5 | dev24/112 | Selenoamino Acid Metabolism | Homo sapiens |
| 6 | dev24/113 | Glycerol Metabolism II | Escherichia coli |
| 7 | dev24/115 | L-Alanine Metabolism | Escherichia coli |
| 8 | dev24/104 | Mitochondrial Beta-Oxidation of Short Chain Saturated Fatty Acids | Homo sapiens |
| 9 | dev24/124 | NAD Metabolism | Saccharomyces cerevisiae |
| 10 | dev24/121 | Phenylalanine Metabolism | Saccharomyces cerevisiae |

## How steps are marked
The solid steps of both runs of a pathway go into one shuffled list with no word on which run, or how many runs, they came from. One reader marks
each step right or wrong for the species and the pathway from database records, and each search as on or off the pathway. A script then gives the
marks back to the two runs. Known steps are PathBank's, counted by the usual script, for comparison only.
## Results, marked pairs only
Backed is Right out of Solid. Covered is Known steps found, with dashed steps in brackets. A run a safety filter stopped was not retried and is counted in its own column.
Gemma's cost is what OpenRouter billed. Sonnet ran as subagents on the subscription, so it has no dollar figure: its text volume is given instead.
Marking stopped by a safety filter, not retried, left unmarked: dev24_114.
Not sent for marking, because a filter had already stopped the Sonnet run on the same pathway: dev24_120.

| Pathway | Model | Known steps found (with dashed) | Solid | Right | Wrong | Unclear | Repeats | Turns | Searches | Off pathway | Unusable replies | Stopped by filter | Prompts | Cost |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fresh24/204 (abstract_only) | Sonnet | 9/15 (11) | 25 | 17 | 4 | 4 | 1 | 20 | 19 | 0 | 0 | 0 | 65 | 532k characters in, 37k out |
| fresh24/204 (abstract_only) | Gemma | 5/15 (6) | 11 | 9 | 2 | 0 | 0 | 8 | 6 | 1 | 0 | 0 | 55 | $0.0138 |
| dev24/120 (failed) | Sonnet | 0/30 (0) | 0 | not marked | | |  | 1 | 0 | 0 | 0 | 1 | 2 | 5k characters in, 0k out |
| dev24/120 | Gemma | 6/30 (6) | 11 | not marked | | |  | 9 | 7 | 0 | 0 | 0 | 10 | $0.0070 |
| fresh24/210 | Sonnet | 1/5 (1) | 2 | 2 | 0 | 0 | 0 | 8 | 7 | 0 | 0 | 0 | 9 | 59k characters in, 2k out |
| fresh24/210 | Gemma | 1/5 (1) | 1 | 1 | 0 | 0 | 0 | 13 | 9 | 0 | 0 | 0 | 14 | $0.0048 |
| dev24/114 (failed) | Sonnet | 0/11 (0) | 0 | not marked | | |  | 1 | 0 | 0 | 0 | 1 | 4 | 12k characters in, 0k out |
| dev24/114 | Gemma | 4/11 (4) | 4 | not marked | | |  | 9 | 8 | 0 | 0 | 0 | 12 | $0.0043 |
| dev24/112 | Sonnet | 10/14 (11) | 29 | 23 | 1 | 5 | 0 | 15 | 14 | 0 | 0 | 1 | 50 | 284k characters in, 19k out |
| dev24/112 | Gemma | 8/14 (9) | 38 | 18 | 18 | 2 | 0 | 12 | 10 | 3 | 0 | 0 | 49 | $0.0169 |
| dev24/113 | Sonnet | 5/16 (6) | 9 | 5 | 4 | 0 | 0 | 7 | 6 | 0 | 0 | 0 | 7 | 64k characters in, 4k out |
| dev24/113 | Gemma | 3/16 (3) | 5 | 4 | 1 | 0 | 1 | 11 | 9 | 0 | 0 | 0 | 11 | $0.0044 |
| dev24/115 | Sonnet | 6/8 (6) | 12 | 7 | 5 | 0 | 1 | 11 | 10 | 0 | 0 | 0 | 42 | 227k characters in, 15k out |
| dev24/115 (abstract_only) | Gemma | 1/8 (5) | 11 | 2 | 9 | 0 | 0 | 9 | 8 | 6 | 0 | 0 | 45 | $0.0120 |
| dev24/104 | Sonnet | 2/9 (3) | 7 | 7 | 0 | 0 | 1 | 10 | 9 | 0 | 0 | 0 | 12 | 85k characters in, 5k out |
| dev24/104 | Gemma | 1/9 (1) | 1 | 1 | 0 | 0 | 0 | 13 | 10 | 0 | 0 | 0 | 13 | $0.0063 |
| dev24/124 (abstract_only) | Sonnet | 14/16 (15) | 23 | 23 | 0 | 0 | 2 | 12 | 11 | 0 | 0 | 0 | 48 | 273k characters in, 30k out |
| dev24/124 (abstract_only) | Gemma | 13/16 (14) | 21 | 19 | 2 | 0 | 2 | 10 | 7 | 2 | 1 | 0 | 46 | $0.0169 |
| All, without pairs where a filter ended a run | Sonnet | 47/83 (53) | 107 | 84 | 14 | 9 | 5 | 83 | 76 | 0 | 0 | 1 | 233 | 1528k characters in, 114k out |
| All, without pairs where a filter ended a run | Gemma | 32/83 (39) | 88 | 54 | 32 | 2 | 3 | 76 | 59 | 12 | 1 | 0 | 233 | $0.0751 |
| All, without pairs where a filter stopped any reply | Sonnet | 37/69 (42) | 78 | 61 | 13 | 4 | 5 | 68 | 62 | 0 | 0 | 0 | 183 | 1244k characters in, 95k out |
| All, without pairs where a filter stopped any reply | Gemma | 24/69 (30) | 50 | 36 | 14 | 0 | 3 | 64 | 49 | 9 | 1 | 0 | 184 | $0.0582 |
