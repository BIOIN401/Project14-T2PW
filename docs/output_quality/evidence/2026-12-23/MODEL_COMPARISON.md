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
