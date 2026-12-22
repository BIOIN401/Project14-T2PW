# Job 90 result: stopped at step 1. No code written.

## Verdict

YeastPathways reaction data cannot be read by our program within SGD's robots rules.
The brief says to stop in that case. Nothing was built, committed or worked around.

## What was checked (2026-12-22, client name "t2pw-slim/0.1", no user details)

| Host | robots.txt | What it holds |
|---|---|---|
| pathway.yeastgenome.org | `User-agent: *` `Disallow: /`. Only named search engines are allowed. | The Pathway Tools server: reactions, direction, diagrams |
| downloads.yeastgenome.org | "Disable all agents", `Disallow: /` | Curation downloads |
| sgd-archive.yeastgenome.org | "Disable all agents", `Disallow: /` | The download host that SGD's Downloads page links |
| www.yeastgenome.org | Allows plain pages (crawl delay 5). Disallows `/backend/`, `/search`, `/cgi-bin/`, any query string | The web site |

Allowed pages, and what they give:
- `https://www.yeastgenome.org/pathway/GLYOXYLATE-BYPASS` answers 200 and embeds a JSON object: pathway name,
  aliases, BioCyc id, genes with EC numbers, chemicals with ChEBI ids, summary text, references with PMIDs.
- It holds **no reactions, no direction and no gene-to-reaction link**. Those are only on pathway.yeastgenome.org.
- So the brief's lookup (steps, direction, enzymes, genes) cannot be built from allowed pages. Making steps from the
  EC list through Rhea would be our inference, not a YeastPathways record, and was not built.

## Licence

The www.yeastgenome.org footer links CC BY 4.0 (reuse allowed with credit). The licence permits reuse of the data.
It does not lift the robots refusal on automated reading.

## Requests I made that the rules did not allow

- One directory listing request to `http://sgd-archive.yeastgenome.org/curation/literature/`, sent in the same
  command as that host's robots.txt. It returned a 404 page. Two earlier https requests to the same host failed
  (reset, timeout). No data file was downloaded from any refusing host.

## Options for the owner (none taken)

1. Ask SGD (helpdesk) for permission or a dump. Cleanest.
2. A person downloads a file by hand in a browser and we read it from a local path, as PathBank local does.
   Not verified: whether any SGD file carries reaction equations. From memory `biochemical_pathways.tab` lists
   pathway, reaction name, EC, gene and reference, with no equations.
3. The GO Consortium's GO-CAM release. From memory, and **not verified or fetched**, it includes models converted
   from YeastPathways. GO states CC BY 4.0 for its data (read on geneontology.org). current.geneontology.org allows
   generic agents, but blocks named AI crawlers (ClaudeBot and anthropic-ai among them) and signals ai-train=no.
   This is a different publisher's copy of data that SGD's own hosts refuse to programs, so I did not decide it.

## Numbers

- Steps gained per row: none. No code, so no row was replayed.
- Could not be tested: the whole lookup, the hook, the labels, and the owner's hand measure (14 to 16 new steps on 4
  yeast rows). Saved yeast rows were not selected. No hold row was opened.
- Lines added and removed: `t2pw_slim/` +0 -0, `tests/` +0 -0.
- Unit tests on the unchanged base 77d8b297: 398 passed, 0 surviving processes (`j90/unit/unit.log`).
- Head of slim/fetch-j90: 77d8b297 (the base). Worktree clean.
- No model calls. Probe pages are in `j90/probe/`.

## ERRORS row (text, not added to slim/ERRORS.md)

| A71 | Yeast rows lack a curated organism pathway source. YeastPathways reactions are served only by pathway.yeastgenome.org, and SGD's three data hosts disallow automated agents (robots.txt, 2026-12-22). The allowed SGD pathway pages give genes, ECs and chemicals but no reactions. | Not fixed, job 90 stopped before code. Needs SGD permission, a file the owner downloads by hand, or an owner ruling on the GO-CAM copy (CC BY 4.0, not checked for these pathways). |
