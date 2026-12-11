VERDICT: CHANGES
Reviewed: oq/OQ-00b-reference 2ab0f09a..a53b33d9 (reviewer: Sonnet, fresh read-only; worktree not modified except this file)

Summary. The chemistry is sound: I re-derived orientation, ChEBI id, coefficient and equation text for every Rhea-backed step
(all four pathways, incl. every complete_alt) from the saved raw records, and found 0 mismatches. The boundary is clean. What
fails is the FORMAT contract and a handful of content calls that would corrupt scoring: eight urea steps sit outside `steps`,
note strings are used as names/places/effects in all four files, several regulation entries carry more than one link, one
cofactor has no molecules entry, and the irinotecan carboxylesterase record is the wrong bond class. All are bounded fixes.

Paths below are relative to docs/output_quality/. "steps[X]" means the step with id X.

=== Findings (most severe first) ===

[blocking] reference/urea_cycle.json `secondary_steps` (A1..A8): a key the brief's schema does not have, holding eight steps.
  Failure scenario: a scorer that reads `steps` (the brief's only step list) scores the urea pathway as 7 steps and silently
  ignores NOS (A1, A2), ODC1/spermidine/spermine synthases (A3-A5), ARG2 (A6), glutamine synthetase (A7) and sGC (A8); a pipeline
  that draws them is then counted as "extra" steps; check_reference.py itself needs a special loop to see them.
  Decision from the paper: they belong in `steps`. The paper states them as part of the pathway it is about, not as background:
  the review's aim is "urea-cycle impairment and arginine/NO metabolism" (Methods, para 1); Fig. 1 is "the hepatocyte urea cycle and
  L-arginine network"; section "Fundamentals of the urea cycle and arginine metabolism" lists NOS, ODC (polyamines), creatine and
  ADMA as the arginine branches and then states NOS ("oxidize arginine to N-omega-hydroxyarginine and subsequently to NO and
  citrulline"), ARG2 ("hydrolyzes arginine to ornithine and urea"), ODC1/spermidine synthase/spermine synthase (Fig. 4 text), glutamine
  synthetase (Fig. 2 legend) and sGC ("catalyze GTP to cyclic GMP"). Background mentions of other pathways (TCA, glucose, fatty acid) are
  what the brief excludes, and those are correctly absent.
  Fix: delete the key `secondary_steps`; append A1..A8 unchanged to `steps` after U7 (keep ids, keep `tier`, which is a useful
  optional key and should be listed in RESULT section 3, it already is). Update check_reference.py to iterate only `steps`.

[blocking] Note strings used as names or places (the brief: a name or place field holds only the name or place; notes go in `notes`).
  Failure scenario: a scorer matching `stated.in` to payload participants cannot match "2 ATP" to "ATP"; a place matcher cannot map
  "environment -> cell" or "liver and intestine (CES expressed in both); circulating CES1 and ..." to any compartment.
  Convention to apply everywhere: a name field = one plain name (an abbreviation in parentheses is fine only in `molecules.name`,
  never in `stated.*`); a `stated.place` = one plain place name or null; when the paper gives two places for one step, a JSON list of
  plain place names; a transport's two ends stay as the single form "<place> -> <place>" with plain place names only. Put every
  qualifier into `notes`. Document the convention in RESULT section 3. Complete list (every instance I found):
  biotin.json
    pathway_place.value "cytoplasm (biosynthesis); cell membrane and environment (transport)" -> "cytoplasm" (transport places live in S6/S7);
    its quote does not mention a place (basis "implied by organism" is acceptable for cytoplasm; say so in notes, not in the value).
    steps[S6].stated.in[0] "biotin (environment)" -> "biotin"; .out[0] "biotin (cell)" -> "biotin"; steps[S7].stated.in/out likewise.
    steps[S6].stated.place "environment -> cell" and steps[S7].stated.place "cell -> environment": keep this exact form (plain ends) or
    state the new convention.
    regulation[0].target and regulation[1].target "endogenous biotin biosynthesis (bioDABFWX operon)" -> "endogenous biotin biosynthesis"
    (see the separate regulation finding); regulation[0].effect and [1].effect carry prose (see below).
    molecules[7], [11], [13], [16] names with "(KAPA)", "(SAM)", "(DAPA)", "(DTB)" are acceptable in `molecules.name` only.
  irinotecan.json
    organism "Homo sapiens (adult human; intestinal microbiota for the beta-glucuronidase step)" -> "Homo sapiens" (rest to notes).
    pathway_place.value "whole body: blood, liver, bile, intestine (gut lumen)" -> "whole body" (see AI-alt-text finding).
    steps[I1].stated.enzymes[2] "butyrylcholinesterase (minor; 'BES' in the Fig. 1 description)" -> "butyrylcholinesterase".
    steps[I1].stated.place "liver and intestine (CES expressed in both); circulating CES1 and plasma butyrylcholinesterase also named"
    -> ["liver","intestine"].
    steps[I2].stated.enzymes[1] "UGT1A9 (minor)" -> "UGT1A9"; steps[I2].stated.place "liver and intestine (UGTs expressed in both)" -> ["liver","intestine"].
    steps[I3].stated.place "liver and intestine ('hepatic versus intestinal contributions')" -> ["liver","intestine"].
    steps[I6].stated.in[0] "irinotecan (CPT-11) in liver" -> "irinotecan (CPT-11)"; .out[0] "irinotecan (CPT-11) in gut lumen" -> same name;
    steps[I7].stated.in/out "SN-38 in liver"/"SN-38 in gut lumen" -> "SN-38"; steps[I8].stated.in/out "SN-38G in liver"/"SN-38G in gut lumen"
    -> "SN-38G"; steps[I6], [I7], [I8] .stated.place "liver -> gut lumen (via bile)" -> "liver -> gut lumen" ("via bile" to notes; the paper's
    own words are "transporting drug from the liver to the gut lumen").
    steps[I9].stated.enzymes[0] "microbial beta-glucuronidase (GUS)" -> "beta-glucuronidase" with "microbial" and "GUS" in notes/aka (organism is not part of an enzyme name).
    regulation[0].target "CYP3A (CPT-11 to APC, step I3)", [2].target "UGT1A1 (step I2)", [3].target "CYP3A (step I3)" -> "CYP3A", "UGT1A1", "CYP3A"
    (`target_step` already carries the step); regulation[1].regulator "sorafenib (Sora+nib)" -> "sorafenib"; regulation[1].effect
    "inhibition (primary on UGT1A1, ancillary on CYP3A)" -> "inhibition" (see regulation finding).
    mentioned_not_placed[2].name "OATP1B1, OATP1B3, OATP2B1" -> three entries.
  urea_cycle.json
    pathway_place.value "hepatocyte: mitochondrial matrix and cytosol (urea cycle); hepatic stellate cells, Kupffer cells and pericentral
    hepatocytes for the arginine branches" -> "hepatocyte" (compartments are in the steps' places).
    steps[U2].stated.in[2] "2 ATP" -> "ATP" (the 2 is already in stated.stoichiometry {"ATP":2}).
    steps[U2].stated.place "mitochondrial matrix (the step follows 'It initiates in...'; the Fig. 1 legend places NAGS, CPS1 and OTC in mitochondria)"
    -> "mitochondrial matrix" (rest to notes).
    steps[U4].stated.in[0] "citrulline (mitochondria)" and .out[0] "citrulline (cytosol)" -> "citrulline"; place "mitochondrion -> cytosol" is fine in the plain form.
    steps[U5].stated.in[1] "aspartate (stated as the substrate the TCA cycle supplies ...)" and .out[0] "arginine (net, with ASL)" -> plain names, see implied-items finding;
    steps[U6].stated.in[0] "citrulline (via ASS1)" -> "citrulline"; steps[U7].stated.in[1] "water (implied by 'hydrolyzes')" -> remove (water is in `complete`).
    A1.stated.enzymes[0] and A2.stated.enzymes[0] "NOS (nNOS, iNOS, eNOS)" -> "NOS" (isoforms to notes) or three entries nNOS, iNOS, eNOS.
    A1.stated.place "nNOS in the nervous system, eNOS in vascular endothelium and hepatocytes, iNOS in inflamed hepatocytes, Kupffer cells and stellate cells"
    -> a list of plain places ["nervous system","vascular endothelium","hepatocytes","Kupffer cells","hepatic stellate cells"]; the isoform mapping to notes.
    A2.stated.place "as A1" -> the same list (a field must be self-contained).
    A5.stated.in[0] "spermidine (the paper says putrescine to spermidine and spermine in two actions)" -> "spermidine" (implied, see below).
    A6.stated.in[1] "water (implied)" -> remove; A6.stated.place "mitochondria of activated hepatic stellate cells (also kidney and immune cells)" -> "mitochondria".
    regulation[0].regulator "N-acetylglutamate (NAG)" -> "N-acetylglutamate"; [4].regulator "peroxynitrite (ONOO-)" -> "peroxynitrite"; [5].regulator
    "nitric oxide (S-nitrosylation)", [7].regulator "nitric oxide (nanomolar)" -> "nitric oxide"; [18].regulator "hepatic glucocorticoid receptor (GR)" -> "glucocorticoid receptor";
    [11].regulator "DNA methylation of the OTC promoter" -> "DNA methylation", [12] likewise (promoter in notes); effects with parentheses at regulation[1], [2], [3],
    [4], [12], [16], [19] -> the bare effect word ("activation", "inhibition", "repression") and the parenthesis into the entry's `note`.
    mentioned_not_placed[1] "asymmetric and symmetric dimethylarginine (ADMA, SDMA)" -> two entries; molecules[30] name with "(decarboxylated SAM)" is fine in `molecules` only.
  artemisinin.json
    pathway_place.value "glandular secretory trichomes of A. annua (AaDHAADH itself is cytoplasmic and nuclear; DBR2 is cytoplasmic)" -> "glandular secretory trichomes"
    (the organism is in `organism`; the enzyme localisations are already in steps[T8] and steps[T10] places).
    steps[T2].stated.out[0] "farnesyl diphosphate (FPP), net, with the next step" -> "farnesyl diphosphate".
    steps[T5].stated.enzymes[1] "CYB5 (stated to catalyse AD to AOH)" -> "CYB5"; [2] "CPR (Fig. 1 legend)" -> "CPR".
    steps[T6].stated.enzymes[1] and steps[T7].stated.enzymes[1] "CYP71AV1 (the paper also assigns ...)" -> "CYP71AV1".
    steps[T10].stated.enzymes[0] "AaDHAADH (dihydroartemisinic acid dehydrogenase)" -> "AaDHAADH"; steps[T10].stated.place "cytoplasm and nucleus" -> ["cytoplasm","nucleus"].
    mentioned_not_placed[1] "mevalonate (MVA) and 2-methylerythritol phosphate (MEP) pathways" -> two entries.

[blocking] Regulation entries that hold more than one link, or prose in regulator/target/effect (the brief: one entry per regulation link).
  Failure scenario: sorafenib is scored as one link although it inhibits two enzymes; a pipeline that draws sorafenib -| UGT1A1 and
  sorafenib -| CYP3A is either credited once or penalised for one "extra".
  reference/irinotecan.json regulation[1]: split into (a) regulator "sorafenib", target "UGT1A1", target_step "I2", effect "inhibition", quote "primarily
  inhibits UGT1A1", and (b) regulator "sorafenib", target "CYP3A", target_step "I3", effect "inhibition", quote "with ancillary CYP3A inhibition" (both quotes
  are in the sentence the entry already cites; put "primary"/"ancillary" in note).
  reference/irinotecan.json regulation[0], [2] (lopinavir -> UGT1A1), [3] (ritonavir -> CYP3A) and the new (b): CYP3A is also the enzyme the file gives for I4 and I5
  (stated.enzymes CYP3A4, CYP3A5), so each CYP3A link has target_step I3 only while the same file says the same enzyme drives I4/I5. Either make target_step a list ["I3","I4","I5"]
  (and say so in RESULT section 3) or add the two extra links. The same applies to ketoconazole (regulation[0]) and ritonavir (regulation[3]).
  reference/urea_cycle.json regulation[5] (nitric oxide, S-nitrosylation, target "CPS1 and ARG1"): three links: NO -> CPS1 (target_step U2), NO -> ARG1 (U7), NO -> ARG2 (A6);
  the current note already admits ARG1 and ARG2 are both named. regulation[8] ("Sp1 and CREB ...") -> two entries; regulation[9] ("hepatocyte nuclear factor 1 and nuclear factor Y ...") -> two
  entries; regulation[17] ("glucose and cAMP pathways") -> two entries; regulation[13] ("HNF-3beta binding site affinity under NO and TGF-beta (activated stellate cells)") -> regulators
  "nitric oxide" and "TGF-beta", target CPS1, effect "maintains low-to-intermediate expression" (the HNF-3beta site to note).
  reference/biotin.json regulation[0], [1]: see the biotin regulation finding.

[blocking] reference/urea_cycle.json: tetrahydrobiopterin is used (steps A1/A2 `stated.cofactors`) but has no entry in `molecules`.
  Failure scenario: a molecule the paper states as an NOS cofactor cannot be recognised by the scorer (no aka, no ChEBI id); my script (stated in/out/cofactors strings vs
  molecules names/aka) found this to be the ONLY stated name in the four files with no molecules entry.
  Fix: add {"name":"tetrahydrobiopterin","aka":["tetrahydrobiopterin","BH4"],"chebi":["CHEBI:15372","CHEBI:59560"]} (ChEBI 15372 "5,6,7,8-tetrahydrobiopterin", 59560 "sapropterin" = the
  (6R)-L-erythro form; both returned by OLS4 on 2026-12-10, response saved in my scratch folder ols_bh4.json). Add `cofactors` (and the molecules-level `note`, `from_paper`... ) to the list of
  schema additions in RESULT section 3; `cofactors` is not listed there today. Rhea's NOS records RHEA:24660/24664 contain no BH4, so it stays out of `complete`, as the notes say.

[blocking] reference/irinotecan.json steps[I1].complete: RHEA:21164 (generic) is the wrong bond class for this step, and its H(+) is not supported.
  Evidence: RHEA:21164 is "a carboxylic ester + H2O = an alcohol + a carboxylate + H(+)" (EC 3.1.1.1). Irinotecan's cleaved bond is a CARBAMATE: ChEBI:80630's own definition (saved
  evidence/OQ-00b/chebi/chebi/80630.json) calls it "the carbamate ester obtained by formal condensation of the carboxy group of [1,4'-bipiperidine]-1'-carboxylic acid with the phenolic hydroxy group of..."; the
  carbamate fragment leaves as amine + CO2, not as a carboxylate + H(+). complete.out currently lists H(+) n=1, which real chemistry does not give for this reaction.
  Failure scenario: the track adds db-labelled participants to the drawing from this record, so "H+" is drawn as a product of irinotecan to SN-38.
  Rhea's carbamate classes do not fit either: RHEA:74171 (EC 3.5.1.137) is for N-METHYL carbamate esters (carbaryl, carbofuran; query saved in my scratch rhea_carbamate.tsv); RHEA:21372 is urethane.
  Fix (smallest correct): keep source "RHEA:21164 (generic)" (UniProt reviewed CES1/CES2 do list it) but set complete.in = [irinotecan, H2O] and complete.out = [SN-38] only (delete the H(+) row), add
  a machine-readable key "class_match":"carboxylic-ester class applied to a carbamate; co-products (amine fragment, CO2) not in Rhea" and keep the existing note. If the orchestrator prefers
  strictness, set source "unverified" instead; do not leave the H(+).

[should-fix] `stated` holds items the paper does not state (brief rule 2: `stated` only what the paper says, null otherwise). The writer tagged these with `stated_implied`, but the values still sit in `stated`.
  reference/biotin.json steps[S2].stated.in ("pimeloyl-CoA"), steps[S4].stated.in ("7,8-diaminopelargonic acid (DAPA)");
  reference/irinotecan.json steps[I4].stated.in, .enzymes and steps[I5].stated.in, .enzymes (CPT-11; CYP3A4, CYP3A5: the sentence says only "this oxidative route");
  reference/urea_cycle.json steps[U6].stated.in, steps[U7].stated.in[1], A5.stated.in, A6.stated.in[1], steps[U5].stated.in[1] (aspartate: the paper names it as the TCA-cycle product that "serves as a substrate for the urea cycle", never in the ASS1 sentence);
  reference/artemisinin.json steps[T3].stated.in.
  Failure scenario: the scorer reads `stated` as paper-stated truth and counts a pipeline that did not name pimeloyl-CoA for BioF as "missing a stated input", or credits one that guessed.
  Fix: leave those `stated` lists empty (or null) and move the values to a sibling key `implied` (e.g. "implied":{"in":["pimeloyl-CoA"]}) with the reason in notes; `stated_implied` can then be dropped. The `complete` block already carries them.

[should-fix] Splits beyond what the paper states (brief rule 1: finest resolution the paper states).
  reference/artemisinin.json steps[T2]+[T3] (lumped_group FPS): the paper states ONE conversion ("FPP ... is generated from IPP and its isomer DMAPP", Fig. 1 legend "FPS: Farnesyl pyrophosphate synthase").
  Geranyl diphosphate appears nowhere in the paper (the molecules entry says so); T2/T3 therefore state a step the paper does not state and a db-only intermediate. Fix: one step "T2" with stated in [IPP, DMAPP],
  out [FPP], enzyme FPS; carry the two Rhea records as "complete_parts":[RHEA:22408, RHEA:19361] (or keep T3 as a dependent `db_detail` step) and say in notes that no single Rhea record covers it. Delete T3 as a separate paper step.
  reference/irinotecan.json steps[I4]+[I5]: one sentence, one route ("This oxidative route yields additional minor metabolites, including M4 and NPC"); no separate reactions, enzymes or substrates are stated. The generic
  CYP record has one "an alcohol" product, so it cannot describe a two-product step either. Fix: merge into one step I4 with stated.out ["M4","NPC"], stated.in/enzymes empty (implied, see above), and set complete.source "unverified"
  (class record unsuitable for two products); drop I5.
  Accepted splits (stated by the paper, no change needed): urea U5/U6 ("ASS1 and ASL sequentially convert it"; the intermediate is in the enzyme name argininosuccinate synthase/lyase), urea A1/A2 ("to N-omega-hydroxyarginine and subsequently to NO and citrulline"),
  irinotecan I6/I7/I8 (three named compounds, one process), artemisinin T5/T6/T7 (the paper lists AOH, AO, AA as successive products).

[should-fix] reference/irinotecan.json relies on the Fig. 1 description, which the paper itself says is AI-generated ("Any alternative text (alt text) ... has been generated by Frontiers with the support of artificial intelligence").
  steps[I1].stated.enzymes[2] "butyrylcholinesterase (... 'BES' in the Fig. 1 description)": "BES" occurs only in that alt text; "butyrylcholinesterase" is independently in the Discussion, so keep the enzyme but drop the BES mapping from notes/value.
  steps[I1].quotes_extra[4] ("indicating enzymes CES1,2, BES, CYP3A4,5, UGT1A1,9, and the formation of M4, APC, and NPC metabolites") is that alt text: remove it from the quote list (a quote must support the step from paper-authored text).
  pathway_place.value "blood, liver, bile, intestine (gut lumen)" with basis "stated": the cited quote (the whole-body PBPK sentence) states none of the four; "blood, liver, bile, and intestine" is the alt text. Fix: value "whole body", basis "stated".
  steps[I6].notes "Bile appears in the Fig. 1 description": delete that sentence.

[should-fix] reference/biotin.json regulation[0], [1]: over-read, and the target label comes from the brief's own example, not the paper.
  The paper (Discussion) says "endogenous biosynthesis is controlled by BirA and transcriptionally repressed in the presence of biotin". It never names the operon as BirA's target and never says BirA is a repressor or that
  biotin "acts through BirA". Failure scenario: a pipeline that reports "BirA -| biotin biosynthesis" is scored against a target ("bioDABFWX operon") the paper does not name for BirA; "acts through BirA" is background knowledge.
  Fix: regulation[0] target "endogenous biotin biosynthesis", effect "control" (direction not stated; note: "text says 'controlled by'"); regulation[1] regulator "biotin", target the same, effect "repression", delete "acts through BirA".

[should-fix] reference/irinotecan.json steps[I3], [I4], [I5] (generic RHEA:17149): approximate chemistry with no machine-readable flag. APC arises by oxidative opening of the terminal piperidine ring and NPC/M4 by further oxidative
  dealkylation, not by the "an organic molecule -> an alcohol" hydroxylation the record writes; the notes say so in prose only. Fix: add "class_match":"approximate" (and for I1 the key in the I1 finding) to every generic block, so the later scorer
  and the db-labelling code can treat these as lower-confidence equations; list them in RESULT section 2 (already prose there).

[should-fix] reference/urea_cycle.json: stated reactions that are in neither `steps` nor `mentioned_not_placed`, or treated inconsistently.
  (a) creatine biosynthesis "via arginine:glycine amidinotransferase" is in mentioned_not_placed[0] with the reason "no substrates or products beyond arginine given", yet the same sentence lists NOS with the same level of detail and NOS became two
  steps; the enzyme name gives arginine + glycine, the paper gives creatine as product. Fix: add a step (in arginine, glycine [from the enzyme name, mark implied], out creatine, enzyme AGAT, place not stated) with source "unverified"
  (Rhea's AGAT record gives guanidinoacetate, not creatine; say so in notes) or give the reason a different consistent basis.
  (b) "iNOS ... producing micromolar to millimolar NO that rapidly reacts with superoxide to form ONOO-" (section "Arginine-mediated nitric oxide cycle"): a stated (non-enzymatic) reaction NO + superoxide -> peroxynitrite; peroxynitrite already has a
  molecules entry and a regulation entry. Add as a step with source "unverified" or list in mentioned_not_placed.
  (c) "providing ornithine for proline synthesis" / "ornithine ... utilized by HSCs for proline and collagen precursor synthesis": stated use of ornithine, no enzyme. Add to mentioned_not_placed.
  (d) mentioned_not_placed[2] glutamate dehydrogenase 2 "reversibly aminates alpha-ketoglutarate" has a stated enzyme, substrate and direction, the same level as glutamine synthetase (A7), which was kept as a step. The stated reason ("not part of the
  network drawn in the paper's figures") applies equally to A7 (Fig. 2 draws it) only in the opposite direction. Fix: either make GDH2 a step (alpha-ketoglutarate + NH3 -> glutamate, place hepatocyte, Rhea lookup) or reword the reason to one rule applied to both.
  Missing regulation links the paper states (add or list in notes as omitted): NAGS promoter DNA methylation ("methylation at CpG sites in the NAGS promoter correlates negatively with its mRNA expression"), SIRT5 desuccinylation and demalonylation of CPS1,
  PKA/PKC phosphorylation of CPS1 (effect "potentially altering"; effect would be "not stated"), caloric restriction -> ARG1 ("significantly upregulates ARG1"), IL-4/STAT6/C-EBPbeta -> ARG1 in macrophages, hypoxia/insulin/glucocorticoid -> ASL transcription.

[should-fix] reference/biotin.json mentioned_not_placed[3] quote does not support its name list: name "BioC, BioH, BioZ, BioI", quote "Depending on the organism, the pimeloyl moiety is provided by different pathways, needing different additional proteins BioW and BioI" names only BioW and BioI. The paper
  names the others one sentence later ("... BioC and BioH [28-30] or BioZ [31]"). Fix: split into four entries and use the full sentence "Depending on the organism, ... BioW and BioI [25-27] or BioC and BioH [28-30] or BioZ [31]" as the quote (it is in the text; check_reference.py will verify it). Also mentioned_not_placed[2] (T component and A component) -> two entries.
  Note BioW is a step enzyme of THIS pathway (S1); the entry's why ("not part of the S. aureus pathway") must not list BioW.

[should-fix] `from_rhea_only` is applied inconsistently, so the D-OQ1 label (db-added vs paper-stated) cannot be derived from the file.
  biotin.json: flagged 0 of its molecules; not stated by the paper for any step yet unflagged: L-alanine, carbon dioxide, hydron, S-adenosyl-4-methylthio-2-oxobutanoate, ADP, (sulfur carrier)-SH, (sulfur carrier)-H, both ferredoxins, 5'-deoxyadenosine, L-methionine, ATP, coenzyme A, AMP, diphosphate, phosphate, water.
  irinotecan.json: flagged 0; Rhea-only: water, hydron, UDP-glucuronate, UDP, dioxygen, both [NADPH--hemoprotein reductase] forms, D-glucuronate. urea_cycle.json: flagged for some (CoA, phosphate, diphosphate, argininosuccinate, NADP+, CO2, decarboxylated SAM, MTA) but not hydron, dioxygen,
  NADPH (the paper names NADPH and molecular oxygen as NOS cofactors, so those two are paper-stated; hydron is not).
  Fix: set "from_rhea_only": true exactly on the molecules that occur in no `stated` list and are not in the paper text; derive it by script and add that assertion to check_reference.py.

[should-fix] evidence/OQ-00b/check_reference.py does not check what a reader of the RESULT doc would assume, and is blind to every format defect above. It does check, and passes honestly (I re-ran it: exit 0, "FINAL SURVIVING COUNT : 0", report C:/t/vis-runs/scratch/oq/review-OQ-00b-1/check.json):
  every quote and quotes_extra occurs verbatim in the paper (whitespace-normalised); every complete.source is a saved Rhea record or "unverified" with notes; the equation text equals the saved text; every non-from_paper ChEBI id occurs in the saved record; sorted coefficient multisets per side match (swapped when reversed).
  It does NOT check: (1) that an id is on the correct SIDE of the record, only that it occurs somewhere (a swapped in/out passes: I verified orientation myself, see "found sound"); (2) coefficients per participant (only the sorted multiset); (3) anything for generic records beyond id presence; (4) that a quote supports its step (admitted by the writer); (5) quotes embedded in `notes` (e.g. biotin S6 notes quote "acquire biotin from the
  environment using the biotin transporters BioY or YigM/BioP", which exists in the paper but is not in quotes_extra, so it is machine-unchecked); (6) schema: names/places free of notes, one regulation link per entry, every stated name has a molecules entry, from_rhea_only consistency, `place` types; (7) that molecules.chebi ids exist in the saved ChEBI files. It also hard-codes C:/t/vis-runs paper paths.
  Fix: add assertions for (1), (2), (6) and (7); I used my scratch scripts C:/t/vis-runs/scratch/oq/review-OQ-00b-1/{orient.py,scan.py} for exactly these and they can be lifted. Add the S6 sentence above to biotin steps[S6].quotes_extra.

[should-fix] reference/artemisinin.json steps[T1]: the quote supports "DMAPP is the isomer of IPP", not a reaction or a direction; the enzyme IDI1 and the IPP-first order come only from the Fig. 1 legend ("IDI1: Isopentenyl isomerase", "IPP: ... DMAPP: ..."). The notes admit this; add "basis":"figure legend only" (or equivalent optional key) so the scorer can down-weight, and put the legend sentence in quotes_extra (it is already there). Not a wrong step: Fig. 1 arrows are described as reported routes.

[nit] reference/biotin.json steps[S7].complete: RHEA:28458 (passive uniport, adds nothing but biotin) states a mechanism the paper does not give for S. aureus (it says "diffusion-like" only for E. coli, and calls S. aureus release "metabolic overflow" / loss). Either set source "unverified" or add "mechanism_assumed": true. The notes already carry the alternative; this only makes it machine-visible.
[nit] reference/irinotecan.json: no mentioned_not_placed entry for the systemic elimination of SN-38G and APC (Table 3 "Elimination - in vivo clearance", CL iv 2 and 20 L/h, "Hepatic clearance" for SN-38G). Add.
[nit] ChEBI: urea_cycle/biotin `phosphate` lacks CHEBI:35780 "phosphate ion" although the file is saved (evidence chebi/chebi/35780.json); biotin molecules[17], [18] ((sulfur carrier)-SH / -H) are ChEBI functional-group entities (29917 "thiol group", 64428 "H group"), not molecules; fine as Rhea writes them but should carry a note.
[nit] reference/biotin.json must_not_appear ["glycogen"]: the justification in RESULT ("word absent from the paper; the brief's template lists it") is not a paper-based justification (any word absent from the paper qualifies). Keep only if the orchestrator wants the brief's example, otherwise leave empty as the other three files do.
[nit] reference/artemisinin.json steps[T10].stated.place "cytoplasm and nucleus": the paper measured it by transient expression in Arabidopsis protoplasts ("Subcellular localization of AaDHAADH in A. thaliana protoplasts", Fig. 3E), not in A. annua; add to notes.

=== Item 3: completeness against the paper (summary, per pathway) ===
biotin: no missing step in the text we have. S1-S5 (BioW, BioF, BioA, BioD, BioB), S6 (BioY import), S7 (release) are each stated (S7 in Introduction and Discussion). BioX is correctly hedged ("may also act as an acyl carrier protein"). S2, S4, S5 substrates are implied by order (flagged). Text cut inside the Fig. 2 legend (an artefact of "<" removal) is real; the Results between Fig. 2G and Fig. 4 are missing; claim in text_limit is accurate.
irinotecan: nothing missing as a step. The step set is exactly what the Introduction/Methods state (I1 CES, I2 UGT, I3 CYP3A, I4/I5 "this oxidative route", I6-I8 biliary excretion, I9 beta-glucuronidase); see splits finding for I4/I5. Not-stated and mentioned lists correct. Only the elimination-clearance omission above.
urea_cycle: core U1-U7 complete and each quote supports its step (U2 "two ATP", U4 transport, U5/U6 sequential, U7 hydrolysis; "3 ATP -> 2 ADP + AMP" agrees with RHEA:18029 + RHEA:10932). Missing/inconsistent: (a)-(d) above plus the regulation omissions.
artemisinin: complete for plant steps T1-T11 (ADS, CYP71AV1 x3, ADH1, ALDH1 x2, DBR2, AaDHAADH, spontaneous oxidation); other items (ART-B, MVA/MEP, chemical reduction, P26L, UV, yeast) are correctly not steps. The only over-resolution is T2/T3.
Steps with unsupported claims about the paper: none found beyond the implied items and splits listed.

=== Item 6: independence ===
I compared the files with PLAN.md section 4 (not the stage files) for names, ids and places that occur there but not in the paper. Found none that originate in section 4: every `stated` name occurs in the paper or in the enzyme/ChEBI/Rhea record named in notes; every molecule marked from_rhea_only is absent
from the paper, consistent with the label. The items that match section 4 / the brief example are: must_not_appear "glycogen" (brief template, PLAN F4), the BirA/"bioDABFWX operon" regulation target (brief template, PLAN F8; see regulation finding, this is the one place where the content follows the brief, not the paper), and P-glycoprotein/BCRP/OATP/MRP2 as mentioned_not_placed (all four are in the paper, and in
the brief template). The writer disclosed reading section 4; independence is "no contamination found", not proven. I did not open any stage file.

=== Checked and found sound ===
- Boundary: 434 added files, 0 modified or deleted; all under reference/, evidence/OQ-00b/, results/OQ-00b.md; no source file, test, cache, .env or *quarantine_report.json.
- check_reference.py re-run through bounded_run.py (label rv00b-1, 300 s): exit 0, PASS, surviving count 0.
- Equations: every Rhea-backed step and complete_alt block in the four files (all except biotin S7, a one-species transport record that the script skipped and I read by eye) re-verified by script against evidence/OQ-00b/rhea/RHEA_<n>.tsv: equation text equal; each listed ChEBI id on the correct side (swapped for reversed T8) with the right coefficient; no record participant dropped from a non-generic block. By eye, extra attention to: biotin S1 (RHEA:14781 BioW), S2 (RHEA:20712 CoA form; ACP form RHEA:42288 correctly not chosen), S4 (RHEA:15805, 3 H+), S5 (RHEA:22060, 2 SAM matches the paper), S6 (RHEA:61388 is indeed the export direction, 0 UniProt enzymes; RHEA:73375 Na+ symport; leaving "unverified" is right); irinotecan I2 (RHEA:63696 specific, UniProt-backed), I9 (RHEA:17633, no phenol-specific record in the saved EC search);
  urea U2 (RHEA:18029, 2 ATP), U3, U5/U6 (RHEA:10932, RHEA:24020), U7, A1/A2 (NADPH forms; the NADH variants RHEA:33939/33935 correctly not used; A2 n=2 explained in notes), A3-A8; artemisinin T1 (RHEA:23284), T4, T5 (RHEA:33003), T6/T7/T9 primaries and complete_alt records, T8 reversed (DHAO->AO printed, AO->DHAO used, NADPH + H+ in), T2/T3.
- Rhea/UniProt claims in notes spot-checked: UniProt lists RHEA:14781 (BioW), RHEA:16861 (BioA), RHEA:22060 (BioB) for S. aureus; no S. aureus BioF reviewed entry under bioF (14-byte empty response); no Rhea hit for AA->DHAA, DHAA->artemisinin, irinotecan, SN-38 (saved empty searches).
- Counts in RESULT section 1 match the files (biotin 7: 6/0/1; irinotecan 9: 1/5/3; urea 7: 6/0/1 plus 8 secondary: 8/0/0; artemisinin 11: 9/0/2) and regulation counts (2/4/20/0) match.
- molecules: every ChEBI id in any complete block is in `molecules`; every listed id I checked resolves to the intended species in the saved ChEBI JSON (e.g. 57618 FMNH2(2-) and 58210 FMN(3-) as Rhea's protein-cofactor stand-ins, disclosed; 16057/57623 = prenyl diphosphate = DMAPP).
- not_stated lists are justified by the paper (checked: no cofactor of AaDHAADH in the text, no transporter for citrulline, no operon/direction for BirA beyond what is quoted).
- The U4 and S6 "unverified" decisions are defensible: retrieved candidate records are named in notes with the reason they are not adopted.

=== RESULT doc (results/OQ-00b.md) ===
Mostly true and unusually candid (discloses reading PLAN section 4, the `python -I -c` probe, the unverified items). Corrections needed: section 3 "Schema additions" omits `cofactors`, the molecules-level `note`, and any `class_match`/`implied` keys added by the fixes; section 2 says the check shows "equation, ChEBI ids and coefficients match" (true for presence and sorted coefficients; orientation is not checked by the script, though it holds); section 5 does not say that quotes inside `notes` are unchecked,
nor that the Fig. 1 description of the irinotecan paper is AI-generated alt text that was used for BES, bile and blood; section 4 does not record the secondary_steps decision as a deviation from the brief's schema (it is under section 3 only). After the fixes the counts in section 1 change (urea steps 15; artemisinin 10 if T2/T3 merge; irinotecan 8 if I4/I5 merge).

=== Not checked ===
- Live Rhea/UniProt/ChEBI beyond the saved responses, except OLS4 for tetrahydrobiopterin and the Rhea "carbamate ester" text search (saved under C:/t/vis-runs/scratch/oq/review-OQ-00b-1/).
- Urea paper: read in full only the Introduction, Methods, section 3 (urea cycle, regulation, arginine metabolism and zonation), the NO-cycle section and the HSC/polyamine passages; the remainder (about 90k characters of NAFLD pathophysiology, drug tables and references) was keyword-searched for reaction/enzyme/transport statements, not read sentence by sentence. Artemisinin: read the Introduction and Results to the enzymology; the methods/yeast/N. benthamiana sections by keyword search. A missed stated step there is possible but I found none.
- Whether Rhea's chemistry holds in the paper's organism/tissue beyond the UniProt reviewed entries the writer fetched; whether the generic class for I3/I4/I5 is the best available (I found no better one in the saved EC searches).
- Whether every aka spelling (misspellings) in `molecules` occurs in the paper: my substring scan was too noisy (short abbreviations match inside longer words) to certify; the long names I checked do occur.
- Independence beyond the PLAN section 4 comparison (no stage files opened).
