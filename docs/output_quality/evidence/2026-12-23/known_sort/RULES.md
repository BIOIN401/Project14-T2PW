# Job 176 labelling rules (written 2026-12-25, before any label)

Every one of the 1,450 known steps (hold rows left out) gets one class. A rule reads records only: the list's own entry,
KEGG, Rhea, Reactome, Plant Reactome, UniProt, from the cache. It never reads whether a run found the step, and it never
rests on memory. The first record that decides is written beside the label. The rules are applied in the order below.

"Main" molecules = what the scorer uses: the side's molecules that are not currency (water, H+, ATP, NAD(P)H, CoA,
phosphate, carriers). A side that is all currency is taken whole.

## 1. list fault (one reason)
- F-noreaction: the two sides are not a chemical change. Both sides name the same molecules (a move between places, a
  binding, a state change of a protein that the entry writes as the same name), or no side holds a small molecule at all
  and the entry's participants are complexes, bound states or classes of protein with no chemical change between them.
  Record: the list entry itself (names, ids). A named covalent change of a protein (phosphorylation, for example) is a
  reaction and is not this.
- F-sum: the same list holds two or more other steps that chain from this step's main input to its main output, and
  no KEGG or Rhea record joins the two ends in one step (an enzyme that does it in one step has such a record, and then it
  is not a sum). Record: the indexes of the parts.
- F-twice: another step of the same list has the same molecules on both sides, all of them, water and H+ aside (either
  direction of writing counts only when the direction is also the same). The second one gets the label, the first stays.
  Steps that differ in NADH against NADPH, in a side molecule or in direction are not twice. Record: the index.
- F-nogene: the step's reaction record carries full EC numbers (or orthologs) and KEGG, asked for this species, answers
  that there is no gene for any of them, the reaction is not spontaneous, and no record of the species says otherwise
  (a Reactome or Plant Reactome reaction of the species, a reviewed UniProt entry of the species with that activity).
  A partial EC, an EC that was never asked, or a species with no KEGG code is not a "no". Record: the EC and the code.
- F-norecord: the molecules or the direction are held by no record. Molecules: the compounds are identified, their
  reactions were read, none joins the main input to the main output, and the entry itself shows why (an impossible
  change: carbon appears or vanishes with no co-substrate, the wrong molecule for the named enzyme, whose record names
  another one). Direction: a record shows the step is only possible the other way. KEGG's written side order is not
  proof. A record that was not found by name or id alone is NOT this: that is "cannot tell".

## 2. other pathway
The step has a reaction record (KEGG) for its molecules, the species is not excluded by F-nogene, the reaction is on at
least one KEGG map or module that is not of the named pathway, and it is on none of the maps or modules of the named
pathway, and no Reactome or Plant Reactome pathway about the name holds it. Which maps and modules are the named
pathway's is fixed once per pathway name from the titles, before any step is labelled (frames.tsv). Overview maps (011xx,
012xx) count for neither side. A pathway name with no map and no module of its own decides nothing: no step of it can be
"other pathway" by this rule. Each such step is marked connected (it shares a main molecule with a step of the same list
labelled real) or unconnected. A step that only the lists's chemistry ties in but that the maps do not hold, and that no
map holds at all, is "cannot tell".

## 3. real
A record backs the reaction and nothing above applies: a KEGG or Rhea or Reactome reaction of these molecules that is on a
map, module or pathway of the named one, or the named pathway has no map of its own and the record and species stand.

## 4. cannot tell
Everything else. It stays in the count as real.

## Scores
covered today = found / all known. covered real = found among (real + cannot tell) / (real + cannot tell). Both numbers
of a ratio come from the same classes.

## Amendments (made after the candidate records were read, before any label was saved; found column still unseen)
A1. Product owner ruling, sent by the coordinator: a new list fault reason "no source". KEGG, Rhea, Reactome and UniProt
   were all really asked for this step's molecules or enzyme, none holds the reaction for any organism, and the list's own
   entry names no paper for it. An answer that is not in the cache is not a "no": such a step stays "cannot tell". A record
   for another organism only is not "no source" (the species rule above applies). It is the last list fault reason tried.
   "Holds": any KEGG record that joins a main input to a main output, or a cached Rhea, Reactome or UniProt answer that
   does. The gold entries carry no paper field, so that part holds for every step.
A2. A reviewed UniProt entry whose PATHWAY line names the named pathway is a record of the named pathway (the brief says
   "not on any record of the named one"). Such a step is real, not "other pathway".
A3. A step whose record is missed by the id match but shown by a Reactome reaction of a pathway about the name is backed
   by that reaction (rule 3).
