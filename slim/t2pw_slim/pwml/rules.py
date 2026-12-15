"""The PWML rule table, in the order the profile applies it: ids, names, vocabulary, structure, closure.

Each row names the old code it was ported from (file:line at 7d6d9dce), so a reader can compare.
Rules from the plan's inventory that slim does not need as a separate row:
- project_db_identity (prefreeze_resolution.py:776-801): the writer reads the PathBank row number from
  Compound.pathbank itself, so there is nothing to project.
- reaction_coupled_transport (strict_quarantine.py:416, 1844-1849): a slim reaction has one place.
- enzyme_ref, non_protein_catalyst, complex_members: part of the closure row.
- visible_entity_state, enzyme_visualization: done by the writer from the states this table builds.
- trusted_short_name: part of short_name_only_pathbank.
- name_in_text flags strip no id: the old code did not honour a refusal made only because the name is
  not in the source (compound_resolution.py NOT_IN_SOURCE_RULE).
"""
from __future__ import annotations

from . import rules_ids as I
from . import rules_names as N
from . import rules_shape as S
from .ctx import Rule

SQ = "src/t2pw/pipeline/strict_quarantine.py"
CR = "src/t2pw/pipeline/compound_resolution.py"
IR = "src/t2pw/pwml/ir.py"
WR = "src/t2pw/pwml/writer.py"

RULES: list[Rule] = [
    # ---- ids ----
    Rule("species_taxonomy", "ids", I.species_taxonomy,
         "PathWhiz needs the species' taxon and class", f"{IR}:3293-3319"),
    Rule("placeholder_identity", "ids", I.placeholder_identity,
         "a placeholder such as 'Unknown' or 'N/A' is not an id", f"{SQ}:837-839"),
    Rule("class_term", "ids", I.class_term,
         "a class of compounds gets no single-molecule id", f"{CR}:420-466"),
    Rule("chebi_disagrees", "ids", I.chebi_disagrees,
         "ChEBI's names do not match ours", "src/t2pw/pipeline/final_payload_chebi_check.py:226-242, 300-373"),
    Rule("refused_ids", "ids", I.refused_ids,
         "an id of the wrong kind is not written", f"{CR}:477-556"),
    Rule("db_match_rule", "ids", I.db_match_rule,
         "the id was matched in a way PathBank does not accept",
         f"{CR}:557-645, 714-771; src/t2pw/mapping/db_resolver.py:433-473"),
    Rule("unconfirmed_fallback", "ids", I.unconfirmed_fallback,
         "an id picked among equal candidates is not written",
         f"src/t2pw/pipeline/compound_confirm.py:211-244, 316-338; {WR}:1536-1555"),
    Rule("short_name_only_pathbank", "ids", I.short_name_only_pathbank,
         "a PathBank id matched only on its short name may be another compound", f"{WR}:689-759, 815-847"),
    Rule("pwc_id", "ids", I.pwc_id,
         "a PathBank row whose PW_C id does not follow its number", f"{WR}:538-577; data/pwc_id_skip.json"),
    Rule("pubchem_sid", "ids", I.pubchem_sid,
         "a PubChem substance id is not a compound id", f"{WR}:580-594"),
    Rule("shared_id", "ids", I.shared_id,
         "two elements with one id would merge in PathWhiz", "src/t2pw/pipeline/fill.py:190-193"),
    Rule("uniprot_organism", "ids", I.uniprot_organism,
         "a UniProt entry from another organism is not written", f"{SQ}:799-889"),
    Rule("complex_component_identity", "ids", I.complex_component_identity,
         "every complex part needs a UniProt id", f"{IR}:3263-3280; src/t2pw/pipeline/stage_contracts.py:238-333"),
    Rule("protein_external_id", "ids", I.protein_external_id,
         "every PathWhiz protein needs a UniProt id", f"{IR}:3168-3175; {SQ}:799-889, 3273-3505; {WR}:1685-1693"),
    Rule("protein_species", "ids", I.protein_species,
         "every PathWhiz protein needs a species", f"{IR}:3160-3167, 3182-3189"),
    Rule("closure", "ids", S.closure, "a step cannot point at a left-out element", f"{SQ}:2810-2864"),
    # ---- names ----
    Rule("forbidden_and_plus", "names", N.forbidden_and_plus,
         "names PathBank refuses", "src/t2pw/pipeline/process_normalizer.py (strict post-normalization gates)"),
    Rule("same_entity_names", "names", N.same_entity_names,
         "one name, one element", f"{SQ}:2117-2167; {IR}:693-840"),
    Rule("gene_vs_protein", "names", N.gene_vs_protein, "a gene and its protein share a name", f"{SQ}:1920-1976"),
    Rule("one_kind_per_name", "names", N.one_kind_per_name, "one name, one kind", f"{SQ}:1979-2108"),
    Rule("complex_names", "names", N.complex_names,
         "protein and complex names must differ", f"{SQ}:708-785"),
    Rule("closure", "names", S.closure, "a step cannot point at a left-out element", f"{SQ}:2810-2864"),
    # ---- vocabulary ----
    Rule("default_places", "vocabulary", N.default_places,
         "every step needs a place", f"{IR}:1779-1798, 372-384, 473-497"),
    Rule("place_vocabulary", "vocabulary", N.place_vocabulary,
         "place names must be PathWhiz rows or carry an ontology id",
         f"src/t2pw/pwml/vocabulary_map.py:251-335; {WR}:1073-1086, 1088-1178, 1162-1172"),
    Rule("interaction_type", "vocabulary", N.interaction_type,
         "PathWhiz stores only a fixed set of interaction types",
         f"{IR}:79-131, 2591-2670; src/t2pw/pwml/interaction_types.py:33-134"),
    Rule("nucleotide_and_labels", "vocabulary", N.nucleotide_and_labels,
         "DNA and RNA are nucleic acids; bare symbols are gene labels", f"{WR}:982-1002, 1658-1666, 3366-3377"),
    Rule("spontaneous", "vocabulary", N.spontaneous, "spontaneous only when the source says so", f"{WR}:1879-1882"),
    # ---- structure ----
    Rule("possible_steps", "structure", S.possible_steps, "possible steps are not exported", "slim rule"),
    Rule("out_of_scope", "structure", S.out_of_scope, "outside the pathway", f"{SQ}:1541-1556"),
    Rule("reaction_sides", "structure", S.reaction_sides, "a reaction needs two different sides", f"{IR}:3403-3416"),
    Rule("transport_state", "structure", S.transport_state,
         "a transport needs two different places", f"{IR}:2410-2430, 2476-2495"),
    Rule("transport_size", "structure", S.transport_size, "at most 3 cargo per transport", f"{IR}:3936-3942"),
    Rule("regulation_ends", "structure", S.regulation_ends,
         "an interaction joins two elements, not a step", f"{WR}:2030-2060"),
    Rule("enzyme_complex", "structure", S.enzyme_complex,
         "enzymes and transporters are complexes in PathWhiz",
         f"{IR}:2036-2051, 3483-3535; {SQ}:3152-3264; {WR}:1944-1960"),
    # ---- closure, repeated until stable, then the states ----
    Rule("closure", "closure", S.closure, "a step cannot point at a left-out element",
         f"{SQ}:2810-2864, 2971+, 3097-3115, 4420-4436"),
    Rule("biological_states", "closure", S.biological_states,
         "one biological state per place a step uses", f"{IR}:3322-3324, 3359-3384, 3590-3608"),
]
