# Known errors, why they happen, and how to fix them

A running list. Each time we look at a pathway and spot something wrong, it goes here.

Started 2026-12-15 from the 43-run plant batch on the slim code (8a8ed13e, RAG on) and the older drawings
checked the same day. 35 of the 43 runs gave a pathway. The numbers below come from those 35 unless stated.
**Nothing here is fixed yet.** Biology was judged from general knowledge, not checked against the papers.

## How to add an error

1. Find the category that matches the **cause**, not how it looks in the drawing.
2. Add a row: what is wrong, which pathway and step, why it happened, what would fix it.
3. Check the cause in the run folder first (the quote in `pathway.json`, then `notes.md` and `checks.md`).
   Write "cause not checked" if you did not.
4. When it is fixed, write the commit in the Status column. Do not delete the row.

## The short version

| | Category | Main cause | Size |
|---|---|---|---|
| A | Paper fetching | Publisher blocks the full text, and the run carries on with the abstract | 21 of 43 runs read only an abstract; all 8 failures are among them |
| B | Filling gaps from other papers | Not built. Given a PMID, a run never looks at a second paper | 35 of 35 runs used one paper. 188 gaps, 5 closed |
| C | Duplicate steps | Only exact copies are joined | 2 clear duplicates in the new drawings, 1 in an old one we wanted to send |
| D | Wrong or unsupported steps | The model's quote is checked, but a failed check changes nothing | 137 of 283 stated steps are flagged |
| E | Missing molecules | Rhea's extra molecules are added only if they are on a short common list | 22 left out |
| F | Places | The paper gives none, or we guess from the wrong neighbour | 108 of 311 drawn steps have no place, 24 more are guessed |
| G | Real steps greyed out | The model decides alone what belongs to the pathway | At least 2 pathways |
| H | Names and labels | Conditions, tissues and cut-off names become elements | Several |

**Order I would fix them in:** B1 and A1 to A3 (missing steps and missing papers cause the most loss), then D1,
C1, G1, F1, E1, and the rest as they come up.

## A. Paper fetching

| # | What goes wrong | Seen in | Why | Fix | Status |
|---|---|---|---|---|---|
| A1 | The run uses only the abstract and still finishes as "ok" | 21 of 43 runs | `inputs/pubmed.py` falls back to the abstract and leaves only a warning note | Give the run its own status, such as "abstract only, needs PDF". Show it in the summary, the web page and the drawing | fixed in 0cecb2f6 (job 2): the run finishes as `abstract_only`; summary.json `needs_pdf`, job page line and drawing title say which PMIDs need a PDF |
| A2 | Full text cannot be fetched, though PMC has a copy | 16 papers, for example 22303266 (histidine), 22303258 (tryptophan), 22303267 (glutathione) | Europe PMC answers with an error or not at all. For the 3 checked at NCBI, the publisher does not allow the XML download. A third free source (NCBI BioC) has none of the 16 either, while a control paper worked. **Retrying will not help** | Ask for the PDF. Before a batch starts, test every PMID and print the list of PDFs to download | partly fixed in dfeb55cc (job 1): when PMC gives no text, the run now looks for a free PDF by DOI (Unpaywall, OpenAlex, Semantic Scholar), saves it and reads it. Publisher-blocked papers such as 22303266 still need a PDF from the user; the list of those comes in job 3. CORE added in fe41a6e7 (job 9). Crossref free links added in ecdccb2b (job 10): live on the 20 blocked rows 0 gained text (11 had no free link listed; OUP PDFs fail to connect, Wiley/Elsevier text-mining links need a token) |
| A3 | A PDF given with its PMID counts as a second, separate paper | Any run with `--pmid` and `--pdf` (read in the code, not run) | `run.py` `stage_papers` gives the PDF its own id, `PDF:<name>`, next to the abstract | Let a PDF be tied to a PMID, so its text replaces the abstract and the citations stay right | fixed in 0cecb2f6 (job 2): `--pdf PMID=path` or a file named `<pmid>.pdf` replaces that PMID's abstract; one paper `PMID:<pmid>`, source `pdf_user` |
| A4 | The notes do not say why a fetch failed | All of A2 | `full_text` reports "HTTP 500" or "no full text body" and does not read NCBI's reason | Keep the reason: publisher blocks it, no PMC copy, or server down. Retry only the last one | fixed in dfeb55cc (job 1): `Fetched.fetch_reason` is publisher_blocks, no_free_copy or server_down, and the note says it in plain words. Only server errors are retried; 401/403 are not |
| A5 | The paper is the wrong one for the target | Melon paper 20065117 names none of its 5 targets. Camelina paper 25969557 gives neither of its 2 | A PMID from the user is never checked against the pathway name | After fetching, check that the target molecule, or a synonym, is in the text. If not, warn before any AI call | fixed in ed56e3bb (job 3), in the pre-flight only: `preflight` warns, a normal run does not check yet |
| A6 | A name search can pick papers we cannot read | Name-only runs (read in the code, not run) | `inputs/search.py` ranks by organism and steps, not by whether full text is available. It also needs the exact pathway name in the title or abstract | Prefer papers with readable full text. Also search by the target molecule and its synonyms | fixed in ed56e3bb (job 3); open-access subset preferred when relevance is close, ecdccb2b (job 10): `search.rank_key` adds 2 steps for Europe PMC `isOpenAccess=Y` (not `inPMC`, which the publisher can still block) |
| A7 | A blocked paper gives 0 steps | Histidine (22303266) and the other blocked rows whose abstract names no step | `run.py` `stage_extract` stopped with "The model returned no steps ..." when the abstract held no step | When every paper is `abstract_only`, build the route from a KEGG module (rule P-17 lifted), keep the abstract's steps, add open-paper sentences as evidence | fixed in f9e75362 (job 8). `lookup/kegg.py` picks the module whose name and product fit the pathway (find/module), reads its ordered reactions, compounds and the organism's genes (get/rn, get/cpd, link/<org>/ec) and adds them as `filled` steps with db evidence KEGG (module, reaction id, EC, genes); an abstract step is joined (KEGG evidence added, its place, enzyme and status kept), never duplicated. No module: the map's reactions, `possible` only. `llm/kegg_papers.py` adds a sentence from up to 2 open full-text papers when it names both main compounds, or one and the enzyme (whole words, no LLM). Live: histidine 0 to 10 steps (M00026), tryptophan 0 to 5 (M00023, 2 with an open-paper sentence). Partial: the run status stays `abstract_only`; steps have no place unless the abstract or UniProt gives one (F2); only the first of a module's alternative reactions is drawn (the others are named in the evidence note); KEGG modules cover mainly core metabolism, so a pathway without a module gets only possible map steps or nothing; a blocked paper with no abstract at all still stops in `stage_papers`; open-paper matching is exact-name, so few steps get a sentence (histidine: 0 of 10) |
| A8 | The KEGG frame runs only when every paper is abstract-only | A run with one full-text paper and one blocked paper, where the full-text paper gives no route steps (read in the code, not run) | `run.py` `stage_extract` line 242: `blocked = bool(pw.papers) and all(p.text_source == "abstract_only" for p in pw.papers)`. The KEGG frame (line 248), the "no steps" stop exemption (line 243) and the open-paper evidence (line 258) all need `blocked`. One paper with full text makes it False, so an empty extraction raises `Stop` ("The model found no pathway steps in the paper text." or, line 239, "The model returned no steps for any of the N text chunks.") and a thin one gets no KEGG steps at all | `run.py` `stage_extract`: `blocked` is now true when ANY paper is abstract-only (it was: all). Per place: (1) frame: `lookup/kegg.py` `frame` runs whenever a paper is blocked; the paper's steps win (an equal step is joined, its place, enzyme and status kept). (2) stop exemption: kept for any blocked run, but the stop is re-raised when KEGG adds nothing, and when KEGG does rescue an empty extraction a warn note says the full-text paper gave no steps and every step comes from KEGG, so a real empty extraction is never hidden. (3) open-paper evidence: runs when the frame ran, as before. New with it (job 14): when no paper is blocked, `frame(..., between=True)` runs a skipped-step check: only a module step that lies between two module steps the run already has, and that it lacks, is added (filled, KEGG module + reaction id); nothing before the first or after the last matched step, none of our steps touched, no map steps; it is skipped when the full frame ran, and a second call adds nothing. `pick_module` now also matches a module named "X pathway" (shikimate, M00022). Not covered: a step we have under other compound names counts as lacking (a possible near-duplicate) | fixed in 88a4fc01 (job 14) |
| A9 | A name search finds no paper | Taurine and hypotaurine metabolism (human, test set 2026-12-18): 30 papers checked, none named a step in its abstract, run failed | `inputs/search.py` keeps only papers whose abstract names a step; a broad metabolism name gets reviews and clinical papers | Search by the target molecule and its enzymes (cysteine dioxygenase, cysteine sulfinic acid decarboxylase), or take PubMed ids from the PathBank `references` rows (not done: PathBank is the answer key) | partly fixed in job 16: a name-only run takes the KEGG and Reactome (human) or Plant Reactome (plants) steps as a frame (`lookup/reactome.py`, `inputs/name_search.py`), searches Europe PMC and PubMed with the frame's enzyme names (up to 8 reviews judged first, a review wins a tie, 3 papers kept), and no longer stops when no paper passes: the frame steps stay, marked by source and reaction id in `pathway.json`, with a warn note. Taurine now finishes (0/9: KEGG gives a map, so its 25 steps are `possible`, and Reactome has no taurine pathway; the search still found no paper whose abstract names steps). Urea 4/9 as before. Frame sources (KEGG, Reactome, Plant Reactome plus the reaction id) are now in the SBML notes of reactions and transports. Plant Reactome search is down (HTTP 500), its hierarchy answers, but no plant row was run, so the Plant Reactome frame is untested end to end; Python on this machine cannot verify reactome.org or plantreactome.gramene.org: the Windows Intermediate CA store holds an expired cross-signed ISRG Root X2 (serial 079E492886376FD40848C23FC631E463, expired 2025-09-15) that Python picks up. The product owner fixes this on the machine (remove that certificate); no code change, and verification stays on. The job-16 runs set `SSL_CERT_FILE` to a PEM with the self-signed ISRG Root X2 only |
| A10 | The KEGG skipped-step check stopped silently on most runs, and never looked at a lumped step | Test set 2026-12-18 (SCORES.md): shikimate, aba, urea, histamine gave no KEGG check and no note; only caffeine worked | The check ran inside `stage_extract`, before the compound id lookup, so it matched our steps to the module by compound name only; fewer than 2 name matches returned `{}` with no note. It also only added a step between two module steps we already had, so a paper sentence "A is converted to C" (our A -> C, the module's A -> B -> C) got nothing | `run.py` stage "kegg check" now runs after the lookups (the old call in `stage_extract` is gone), only when the full frame did not run, and, when it added steps, looks up only the compounds and proteins it added (`kegg.look_up_added`: the other elements are hidden from the two passes, so nothing is looked up twice, and `chebi_families` is merged, not rebuilt). `lookup/kegg.py` `known` matches a KEGG compound to ours by KEGG id first, then name. `locate` takes an ordered list of steps (so a Reactome route can use it later) and finds our exact matches and our lumped steps (start like step i, end like step j > i). A lump gets steps i..j added as `filled`, db evidence KEGG with module and reaction ids and a note on the lump; the lump is never changed, and `build/summary.py` marks it a summary where its enzymes allow. A lump that a chain of our own steps already sums up is skipped (proline: the paper's chain was there under other names). A stop writes a note (no module, or N of M steps matched); a run with nothing missing writes one too. Real output (job 17, live): shikimate 6 of 7 module steps matched, urea 2 of 5, nothing missing, scores unchanged (6/7, 4/9). Derived replay of a real run with 2 steps replaced by one lump (shikimate, DHQ -> shikimate): both steps came back from KEGG and the lump was marked a summary. Not covered: aba matched 1 of 4 (ABA-aldehyde has no KEGG id); histamine matched 0 of 10 because `pick_module` takes histidine biosynthesis M00026 for "Histidine metabolism" (open); shikimate still misses DAHP -> 3-dehydroquinate because the paper's "pyranose DAHP" is a different compound from DAHP (open) | fixed in 78c63f1e (job 17) |
| A11 | The KEGG frame took a module the organism cannot run, missed a "pathway" module, and left every map step `possible` | Test set 2026-12-19: histamine ("Histidine metabolism", human) took M00026 histidine biosynthesis with `kegg_genes=0` (3/18, 21 extra); creatine ("Creatine biosynthesis") 1/3; taurine 0/9 | `pick_module` took the first module whose name fits, with no look at the organism's genes; `kind_ok` needed the word "biosynthesis" in the module name, so M00047 "Creatine pathway" was rejected; a map frame was undirected, so all 25 taurine steps stayed dashed and unscored | `lookup/kegg.py`: `modules` yields the fitting modules in KEGG's order (`pick_module` is its first); with an organism code, a module whose steps' EC numbers have no gene in the organism is skipped with a note naming it, and the next one is tried (a module with no EC number is never skipped; no code: as before). For a biosynthesis or degradation name a module whose name says neither word also fits when its subject is the target. `lookup/kegg_map.py` `on_route`: on a map frame, reactions with the target (for "A and B metabolism" both names) among their products, then up to 4 steps back through reactions that make a substrate of a taken one, read in the direction toward the target, cofactors (`is_currency`) not followed, only reactions the organism has a gene for; these are `filled` (stated, oriented toward the target, note "from KEGG map <id> ... reaction <id> ...; on a route to <target>"), the rest stay `possible`. Live (cached model answers): histamine M00045 histidine degradation, M00026 skipped, 5/18 with 13 extra; creatine M00047, 3/3 with 2 extra; taurine 6/9 with 3 extra, 7 of 25 map steps filled (R00893, R01682, R02466, R02467 on the cysteine/cysteate to hypotaurine/taurine route; R01686, R01687, R03720 other reactions that make taurine). Replay of `pick_module` plus the gene filter for the 12 set names: only histamine and creatine change. Not fixed: the hypotaurine to taurine step (R12959) has no human gene in KEGG, so it stays `possible`; R01686, R01687 and R03720 make taurine in KEGG but are not the main human route; histamine still has 13 extra steps (not traced) | fixed in the job 18 commit (branch slim/fetch-j18) |

## B. Using several papers to fill gaps (RAG)

**This is the biggest missing piece.** What happens today:

- With a PMID, only that paper is read. No search runs, so **no second paper is ever used**.
- `SLIM_RAG=on` does not bring in papers. It only shortens long ones (over 12,000 words) that came from a name
  search. Since 8a8ed13e, papers given by PMID are never shortened, so **RAG did nothing in this batch**.
- The "second look" for gaps (`llm/second_look.py`) rereads one part of the **same** paper.

| # | What goes wrong | Seen in | Why | Fix | Status |
|---|---|---|---|---|---|
| B1 | Gaps stay open | 188 gaps found, 5 closed. Abscisic acid (old build) has no step from trans-neoxanthin to 9-cis-neoxanthin | Nothing searches for another paper | Build the gap search below | fixed in d2a9172f (job 5), not yet run live: `llm/gap_papers.py` runs after the second look. Partial: the target must be named like the pathway or a ChEBI synonym (read on the 37 old pathway files: 20 have no such compound, for example Hexadecanoic acid ends at "free fatty acids", so they get no search; see H3), and only 2 of the 37 have a gap on the route today |
| B2 | The gap list has false gaps | Most runs | Any loose end of a core step counts, including side products | Rank gaps: first those on the route to the target, then the rest. Only search for the first kind | fixed in d2a9172f (job 5): only gaps on the route to the target are searched (route broken, unmade input leads to the target, unused output is a tip the start reaches), at most 3 per run. The "rest" are not ranked, just skipped |
| B3 | The second look is asked about only one part of the paper | Long papers | `_best_chunk` picks one part | Use RAG here: fetch the few passages nearest to each gap, from all papers | fixed in d2a9172f (job 5) for the gap search: the 3 passages nearest each gap come from the papers it found (embeddings, or a count of the gap's names when the server is down). The second look itself still reads its one best chunk of the given paper |

**The gap search to build:**

1. After the second look, list the gaps on the route to the target molecule.
2. For each gap, search with the two molecules, the enzyme if known, and the organism. `find_papers` can be
   reused, with a gap query in place of the pathway name.
3. Keep the best 2 or 3 papers with readable full text. Same organism first. If it is another species, say so.
4. Use RAG to pull the passages nearest to the gap. This is the job it suits: finding a passage in many papers,
   not cutting down the main one.
5. Ask the model for the missing step, with the second look's existing rule: the quote must be in the text word
   for word and must name the molecules.
6. Merge it, citing **its own** paper, and mark it in the drawing as coming from another paper.
7. Cap the papers and AI calls per run, and write in `notes.md` what was searched and what was refused.

The old build's RAG shows what to avoid: it ran on 14 of 15 jobs and added nothing, because nearly every step was
refused for an unclear quote, and most passages came from the job's own paper.

## C. Duplicate steps

**Why they are not cleaned.** Three clean-ups exist, and each misses this case:

- `build/merge.py` `_same_reaction` joins two steps only if the main molecules **and** the place are identical.
- `build/name_join.py` joins spellings of one name, before any database id is known.
- `build/summary.py` hides a step that sums up a chain of **two or more** steps. A shorter copy of **one** step is
  not covered.

Tested on the slim code with made-up steps: an exact copy joins. These three do **not**: a copy missing one
molecule, a copy with no place, and a copy that says "chloroplast" where the other says "plastid".

| # | What goes wrong | Seen in | Why | Fix | Status |
|---|---|---|---|---|---|
| C1 | The same step is drawn twice, once with less detail | Hexadecanoic acid, old build: R6 and R8 (acetyl-CoA to malonyl-CoA; R8 has no bicarbonate and no enzyme). Arginine: R12 and R22 (urease) | The paper says it twice, once in short form, and the molecules are not identical | Fold the short copy into the full one when its molecules are all in the full one, the places do not conflict, and it names **no enzyme of its own**. Keep both quotes | open |
| C2 | The same step sits in two places that are really one | Ascorbate R8 and R19 (last step) | "Intermembrane space of mitochondria" is not on the list of known spellings, so it became a new place. The paper also names the inner membrane | Fix the spelling (F3). Treat a place inside another as compatible: inner membrane and mitochondrion, stroma and plastid | open |
| C3 | One copy has no place, the other does | Possible in any run | A missing place counts as a different place | Let a missing place match, if there is only one step it could match | open |
| C4 | Two names for one molecule keep steps apart | The check flagged 9 shared ids | Steps are joined **before** the ChEBI lookup, and nothing joins them afterwards | Run the join again after the lookup, for molecules with the same exact id. Keep class names such as "fatty acid" apart | open |

**Do not over-join.** These pairs look alike but are different reactions, and must stay apart: ascorbate R10 and
R11 (the second has its own enzyme), ascorbate R9 and R13, octadecanoic acid R17 and R18, benzaldehyde R5 and R6
(cytosol and peroxisome). The "no enzyme of its own" test in C1 keeps the first three apart, and the place test
keeps the last. Use all four as test cases.

## D. Wrong or unsupported steps

| # | What goes wrong | Seen in | Why | Fix | Status |
|---|---|---|---|---|---|
| D1 | The kept sentence does not support the step | Threonine: the first two molecules after aspartate are swapped, and the quotes only discuss how the enzymes behave. Asparagine: the quote is "asparagine, synthesized by the ASN1 gene product", so glutamine came from elsewhere | `checks/evidence.py` spots it and flags it, but nothing uses the flag. It flags 137 of 283 stated steps, some harmlessly (abbreviations) | Ask the model once more for a better sentence for each flagged step. If there is none, mark the step `possible`, so it is dashed and left out of the SBML. Never drop it | open |
| D2 | One sentence about two products is read as two parallel steps | Arginine R19: putrescine straight to spermine (should be spermidine to spermine) | The paper says "spermidine and spermine are formed by two different" enzymes and leaves out the order | Compare with Rhea: the enzyme's own reaction starts from spermidine. Show that as a suggested correction | open |
| D3 | An enzyme is drawn as a transporter | GABA T3 (GHB dehydrogenase). Ascorbate, old build, T4 (L-GalDH) | GABA's sentence mentions a transport and an enzyme together, and the model joined them. Old build: cause not checked | If a transporter's name or EC number says it is an enzyme, move it off the transport, with a note | open |
| D4 | The paper itself is wrong or loose | Sucrose: the paper says SPS does the last step (it is the phosphatase). Dodecanoic acid: 14:0 straight to 18:0 | We copy the paper faithfully | Keep the paper's version, add a visible "disagrees with Rhea" mark | open |
| D5 | A chain is squeezed into one step | Serine R8: cysteine straight to S-adenosylmethionine. Octadecanoic acid R1 | The paper sums it up, and the steps between are not in it | Draw it as "several steps". The gap search (B) can fill it in | open |
| D6 | A starting molecule is missing | Asparagine: aspartate | Abstract only, and it does not name aspartate | Fill from Rhea, marked as such (see E1) | open |
| D7 | A step with no basis in the route | Urea cycle (test set 2026-12-18) r4: histidine to N-carbamoylglutamate | Not checked; the step is stated, not possible | Check the quote; NCG is made from glutamate and carbamoyl phosphate | open |

## E. Missing molecules

| # | What goes wrong | Seen in | Why | Fix | Status |
|---|---|---|---|---|---|
| E1 | A by-product is left out although Rhea has it | Tyrosol R1: hydrogen peroxide. 22 cases in all | `lookup/rhea.py` `apply` adds only molecules on the "common side molecule" list. The rest get a note | When the Rhea record is a sure match, add them too, marked "from Rhea". Start by adding hydrogen peroxide to the list | fixed in 2a8996e5 (job 6): `apply(..., sure=True)` adds a record's other ChEBI-identified molecules, marked "from Rhea <id>", when the match is sure = exactly one fit, found through an enzyme UniProt id or EC number, no LLM tie-break. Unsure matches (a tie, or a ChEBI-pair match) still only note. A molecule the step already names is not added. Hydrogen peroxide was not put on the side list: that list is `vendor/currency.py` (untouched, and it also drives drawing), and a sure match adds it as a main molecule anyway |
| E2 | Steps have no enzyme | 35 of 311 drawn steps | The paper does not name it there, or it was missed | Suggest one from Rhea or UniProt for that organism, marked as not from the paper. Plant Reactome probe (job 6, 2026-12-17, not built): `https://plantreactome.gramene.org/ContentService/` has an expired TLS certificate (Python verification fails), and with verification off `search/query?query=melatonin` (with or without `types=Pathway`, `species=`) answers HTTP 500 and `data/database/version` answers plain text only. No clean JSON pathway search, so it is not a usable candidate yet. Retry when the certificate is renewed | open |
| E3 | A named enzyme has no step | Test set runs with a named enzyme that no step uses: delta-OAT (arginine), NCED3 and CYP707A3 (aba), PRODH2 (proline), chorismate mutases (shikimate); they only appear as regulator targets | The extraction keeps a protein named in a regulation even when no step names it. `lookup/rhea.py` only fills the steps that exist | `rhea.fill_enzymes` (run.py stage "rhea enzymes", after the Rhea step fill): for such a protein with an EC number (paper or UniProt), ask Rhea by `ec:`; add the step only when exactly one record shares a main compound (ChEBI) with the pathway, the pathway's own steps show which way it runs (it uses what a step makes, or makes what a step uses), every part has a ChEBI id and no step already uses the record. The step is `filled`, evidence "Rhea RHEA:n, EC x", the enzyme attached. Otherwise a note on the protein lists the candidates. Real output (job 17, every saved run in the main checkout replayed live, no AI): no step was added, only notes: 3 records (NCED3), no shared compound (FBPase: 1 record, KASI: 1, PRODH2: 2), direction not shown (delta-OAT), a generic part (CYP707A3), the reaction is already ours (chorismate mutases). Repair round: `rhea_ec.fill_enzymes` (moved out of `rhea.py`) skips a record whose reaction one of our steps already has in either direction, and takes an EC only from the paper or from an exact UniProt match (accession, gene symbol, score 1.0), naming the source in the evidence: a fuzzy match (0.86) had given "pyruvate dehydrogenase" the EC of its kinase, 2.7.11.2 (ethanol run), and chorismate mutase an EC by name only. Derived replay with r8 removed from the shikimate run and its UniProt match set to exact in the copy: chorismate -> prephenate came back as a `filled` step, RHEA:13897, EC 5.4.99.5 | fixed in 78c63f1e (job 17) |

## F. Places

| # | What goes wrong | Seen in | Why | Fix | Status |
|---|---|---|---|---|---|
| F1 | A step is put in the wrong place | Proline R1 and R4: synthesis drawn in the mitochondrion. Benzyl alcohol R11: PAL in the peroxisome | `build/place_infer.py` copies the place of a neighbouring step, and **one neighbour is enough**. For proline, that neighbour was the breakdown route, which runs the other way | Need agreement from both sides of the step. Never copy from a step that runs the opposite way. Otherwise leave it as not stated | fixed in b2dea553 (job 7); the first or last step of a route may take its one stated neighbour place as a marked guess, ca. job 14 |
| F2 | Many steps say "location not stated" | 108 of 311 drawn steps. All of melatonin, ethanol and indole-3-acetic acid | The paper does not say, or says it once for the whole pathway and the model does not attach it | (1) Ask once per paper: where does this pathway happen? (2) Use the enzyme's location in UniProt, marked as from the database. (3) Let the gap search look for it | fixed in 2a8996e5 (job 6) for part (2) only: `lookup/db_place.py` gives a placeless step its enzyme's UniProt compartment when all its enzymes map to one known compartment, marked `place_from` "UniProt <acc>" and drawn with the "place" badge. Parts (1) and (3) not done. Not set when the locations are several or unknown (a note lists them) |
| F3 | One place appears under two names | "Intermembrane space of mitochondria", "endoplasmic reticulum (ER)", "OEM", "matrix" | `build/places.py` knows a fixed list of spellings. Anything else becomes a new place | Strip a trailing "(ER)", add these spellings, and match the rest to GO before making a new place | fixed in b2dea553 (job 7). Job 19 joined "mitochondria", "mitochondrial" and "mitochondrial matrix" into the key `mitochondrion` (GO:0005739), as plastid; the intermembrane space and the membranes stay separate. Checked only by replaying `key_for` on the saved urea payload, not in a run: there, transports with the same cargo and places should merge through `_same_transport` (`build/merge.py:229`) and OTC r4/r17 through `_same_reaction`. That is the expected outcome, not yet seen in a run. The urea run also has "hepatocytes" and "proximal_tubule" as compartments (cause not checked) |
| F4 | A tissue, species or experiment becomes a place | "Detached leaves", "bacteria and yeasts", "tomato", "petunia and rose petals", "melon fruit" | The prompt allows a tissue or cell type as a place | Split it in two: compartment, and tissue. Only compartments make areas in the drawing | fixed in b2dea553 (job 7) |
| F5 | A transport has only one side | 12 transports, for example proline T1 and sorbitol T1 | The paper names one side, or only the membrane | For a membrane transporter, take the two sides of that membrane, marked as inferred. Otherwise leave it open | open |

## G. Real steps greyed out

| # | What goes wrong | Seen in | Why | Fix | Status |
|---|---|---|---|---|---|
| G1 | Steps of the requested route are grey | Ascorbate R1 to R3. Benzyl alcohol R11 to R14 | The model labels each step "core" or "neighbour" in `prompts/extract.txt`, and nothing checks the label | After merging, follow the steps back from the target molecule. Any step that leads to it is core, whatever the model said. Stop at common hubs such as glutamate, or everything becomes core | open |

## H. Names, labels and layout

| # | What goes wrong | Seen in | Why | Fix | Status |
|---|---|---|---|---|---|
| H1 | Conditions are drawn as molecules | "Light" (asparagine), "cytoplasmic pH" and "pyruvate accumulation" (ethanol) | Kept as a compound on purpose, so the regulation is not lost | Add a "condition" type with its own shape | open |
| H2 | The route breaks because one molecule has two names | Hexadecanoic acid: "fatty acyl-ACP" and "16:0-ACP", so the last step is drawn apart | One is a class, the other a member of it, so they are rightly not joined | Link a class to its member with a dotted line when the route needs it | open |
| H3 | The end product has a vague name | Hexadecanoic acid ends at "free fatty acids" | That is the paper's wording | When the target is a member of that class, label it with both names | open |
| H4 | Cut-off or junk names | "cis-(" and "(JA)" (jasmonic acid, old build) | Cause not checked. Not seen in the slim runs | Flag names with an unclosed bracket, or that are only a bracketed short form | open, old build |
| H5 | The drawing is hard to follow | Ascorbate, sorbitol | Steps are grouped by place, so one route is spread over several areas. Missing places make it worse | Fix F1 to F3 first, then look again | open |
| H6 | Common molecules get no ChEBI id | Test set 2026-12-18: L-tyrosine, L-DOPA (catecholamine), L-arginine, aspartate, argininosuccinate (urea), L-histidine (histamine), S-adenosylmethionine, succinate. It costs gold matches: catecholamine 2/4, urea 4/9, histamine 2/18 | `lookup/compounds.py` line 136: when ChEBI has several exact hits (neutral, zwitterion, L-form) the id is left unset | Pick by the existing form rules (neutral, stereo-specific, as `chebi_pick` does for phenylalanine), keep the rest as suggestions; PO ruling VIS-18 asks for an accurate, consistent fallback | fixed in ce57b9ff and 76e1d725 (job 15): when `chebi_pick` cannot settle several exact hits the hit whose label carries no charge is taken, else the first, the rest stay suggestions, and the evidence note says which and why; when PubChem lists several ChEBI ids the first is taken the same way. Salts and structureless group entries are excluded: the fallback keeps only hits whose ChEBI record has an InChIKey and a formula without ".", and a PubChem-listed id must share PubChem's InChIKey (repair 76e1d725). Catecholamine live: L-tyrosine CHEBI:17895, L-DOPA CHEBI:15765, 4/4 steps found (was 2/4) |

## Seen in the old build only, not retested on slim

- **Regulation backwards.** Caffeine: receptors are shown blocking the caffeine step, when caffeine blocks them.
- **Regulators in the wrong place.** Carotenoid: the light receptors PHYA and PHYB are drawn inside the plastid.
- **Wrong input molecule.** Catecholamines R7: fumarate is an input of the step from dopamine to norepinephrine.

## Decided by Angad, 2026-12-15

1. **D1: yes.** A step with no supporting sentence in the paper is changed to `possible`. It stays in the data and
   is drawn dashed, but is left out of the SBML. This is an exception to `RULES.md` rule 9 (checks only flag), so
   update that rule when D1 is built.
2. **B: yes.** A gap may be filled from a paper on a different species, but only when the same species has nothing,
   and with the species shown on the step.
3. **F2: yes.** A place may come from UniProt when no paper states it, marked as from the database.

Work on the fixes starts after the weekly usage limit resets on 2026-12-17.

## Rules any fix must keep

From `RULES.md`: never drop anything, merge only true duplicates, Rhea never overrides the paper, every element
has a source, and no on/off switches for behaviour. Each fix needs an offline test built from the real case in its
row, and a rerun of pathways that are right today (shikimate, serine, sorbitol) to show they did not get worse.
