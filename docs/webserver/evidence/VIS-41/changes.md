FILES_TOTAL=77
SBML_CHANGED=artemisinin.sbml,ceramide-sphingolipid.sbml,irinotecan.sbml,sour-taste.sbml
NON_SBML_CHANGED=
LIBSBML_ERRORS=0
LIBSBML_WARNINGS=504

| artemisinin.html | identical |
| artemisinin.kgml | identical |
| artemisinin.pwml | identical |
| artemisinin.sbgn | identical |
| artemisinin.sbml | CHANGED |
| artemisinin.svg | identical |
| biotin.html | identical |
| biotin.kgml | identical |
| biotin.sbgn | identical |
| biotin.sbml | identical |
| biotin.svg | identical |
| ceramide-sphingolipid.html | identical |
| ceramide-sphingolipid.kgml | identical |
| ceramide-sphingolipid.pwml | identical |
| ceramide-sphingolipid.sbgn | identical |
| ceramide-sphingolipid.sbml | CHANGED |
| ceramide-sphingolipid.svg | identical |
| chlorophyll.html | identical |
| chlorophyll.kgml | identical |
| chlorophyll.pwml | identical |
| chlorophyll.sbgn | identical |
| chlorophyll.sbml | identical |
| chlorophyll.svg | identical |
| coenzyme-a.html | identical |
| coenzyme-a.kgml | identical |
| coenzyme-a.pwml | identical |
| coenzyme-a.sbgn | identical |
| coenzyme-a.sbml | identical |
| coenzyme-a.svg | identical |
| ent-item6.html | identical |
| ent-item6.kgml | identical |
| ent-item6.pwml | identical |
| ent-item6.sbgn | identical |
| ent-item6.sbml | identical |
| ent-item6.svg | identical |
| enterobactin.html | identical |
| enterobactin.kgml | identical |
| enterobactin.pwml | identical |
| enterobactin.sbgn | identical |
| enterobactin.sbml | identical |
| enterobactin.svg | identical |
| furochromone.html | identical |
| furochromone.kgml | identical |
| furochromone.pwml | identical |
| furochromone.sbgn | identical |
| furochromone.sbml | identical |
| furochromone.svg | identical |
| irinotecan.html | identical |
| irinotecan.kgml | identical |
| irinotecan.pwml | identical |
| irinotecan.sbgn | identical |
| irinotecan.sbml | CHANGED |
| irinotecan.svg | identical |
| lipid-a.html | identical |
| lipid-a.kgml | identical |
| lipid-a.pwml | identical |
| lipid-a.sbgn | identical |
| lipid-a.sbml | identical |
| lipid-a.svg | identical |
| menaquinone.html | identical |
| menaquinone.kgml | identical |
| menaquinone.pwml | identical |
| menaquinone.sbgn | identical |
| menaquinone.sbml | identical |
| menaquinone.svg | identical |
| sour-taste.html | identical |
| sour-taste.kgml | identical |
| sour-taste.pwml | identical |
| sour-taste.sbgn | identical |
| sour-taste.sbml | CHANGED |
| sour-taste.svg | identical |
| urea_cycle.html | identical |
| urea_cycle.kgml | identical |
| urea_cycle.pwml | identical |
| urea_cycle.sbgn | identical |
| urea_cycle.sbml | identical |
| urea_cycle.svg | identical |
| libsbml artemisinin.sbml | read_errors=0 errors=0 warnings=25 |
| libsbml biotin.sbml | read_errors=0 errors=0 warnings=20 |
| libsbml ceramide-sphingolipid.sbml | read_errors=0 errors=0 warnings=35 |
| libsbml chlorophyll.sbml | read_errors=0 errors=0 warnings=71 |
| libsbml coenzyme-a.sbml | read_errors=0 errors=0 warnings=33 |
| libsbml ent-item6.sbml | read_errors=0 errors=0 warnings=29 |
| libsbml enterobactin.sbml | read_errors=0 errors=0 warnings=26 |
| libsbml furochromone.sbml | read_errors=0 errors=0 warnings=22 |
| libsbml irinotecan.sbml | read_errors=0 errors=0 warnings=30 |
| libsbml lipid-a.sbml | read_errors=0 errors=0 warnings=68 |
| libsbml menaquinone.sbml | read_errors=0 errors=0 warnings=30 |
| libsbml sour-taste.sbml | read_errors=0 errors=0 warnings=28 |
| libsbml urea_cycle.sbml | read_errors=0 errors=0 warnings=87 |

### artemisinin.sbml: 12 differing lines
    -          <t2pw:entity name="artemisinin" kind="compound" entityId="e_5" hasSpecies="true" unusedIn="glandular trichomes; cell line">
    +          <t2pw:entity name="artemisinin" kind="compound" entityId="e_5" hasSpecies="true" unusedIn="cell line">
    -      <species id="s_5_unspecified_location" metaid="m_s_5_unspecified_location" name="artemisinin" compartment="c_unspecified_location" hasOnlySubstanceUnits="false" boundaryCondition="false" constant="false" sboTerm="SBO:0000247">
    +      <species id="s_5_glandular_trichomes" metaid="m_s_5_glandular_trichomes" name="artemisinin" compartment="c_glandular_trichomes" hasOnlySubstanceUnits="false" boundaryCondition="false" constant="false" sboTerm="SBO:0000247">
    -            <p>Location not stated for this species; it sits in the unspecified-location compartment.</p>
    +            <p>Placed in glandular trichomes and cell line in the data; a step with no location of its own uses the place of the step's biological state: glandular trichomes.</p>
    -            <rdf:Description rdf:about="#m_s_5_unspecified_location">
    +            <rdf:Description rdf:about="#m_s_5_glandular_trichomes">
    -          <speciesReference species="s_5_unspecified_location" constant="true">
    +          <speciesReference species="s_5_glandular_trichomes" constant="true">
    -          <layout:speciesGlyph layout:id="g_s_20" layout:species="s_5_unspecified_location" render:objectRole="compound">
    +          <layout:speciesGlyph layout:id="g_s_20" layout:species="s_5_glandular_trichomes" render:objectRole="compound">
### ceramide-sphingolipid.sbml: 147 differing lines
    +            <p>Placed in endoplasmic reticulum and Golgi apparatus in the data; a step with no location of its own uses the place of the step's biological state: endoplasmic reticulum.</p>
    -      <species id="s_2_medial_golgi" metaid="m_s_2_medial_golgi" name="ceramide" compartment="c_medial_golgi" hasOnlySubstanceUnits="false" boundaryCondition="false" constant="false" sboTerm="SBO:0000247">
    +      <species id="s_2_lysosome" metaid="m_s_2_lysosome" name="ceramide" compartment="c_lysosome" hasOnlySubstanceUnits="false" boundaryCondition="false" constant="false" sboTerm="SBO:0000247">
    +            <p>Placed by its step's stated state Lysosome state; the paper also places it in endoplasmic reticulum, Golgi apparatus.</p>
    -            <rdf:Description rdf:about="#m_s_2_medial_golgi">
    +            <rdf:Description rdf:about="#m_s_2_lysosome">
    -      <species id="s_2_unspecified_location" metaid="m_s_2_unspecified_location" name="ceramide" compartment="c_unspecified_location" hasOnlySubstanceUnits="false" boundaryCondition="false" constant="false" sboTerm="SBO:0000247">
    +      <species id="s_2_medial_golgi" metaid="m_s_2_medial_golgi" name="ceramide" compartment="c_medial_golgi" hasOnlySubstanceUnits="false" boundaryCondition="false" constant="false" sboTerm="SBO:0000247">
    -            <p>Location not stated for this species; it sits in the unspecified-location compartment.</p>
    -            <rdf:Description rdf:about="#m_s_2_unspecified_location">
    +            <rdf:Description rdf:about="#m_s_2_medial_golgi">
    -          <speciesReference species="s_2_unspecified_location" constant="true">
    +          <speciesReference species="s_2_endoplasmic_reticulum" constant="true">
    -          <speciesReference species="s_2_unspecified_location" constant="true">
    +          <speciesReference species="s_2_lysosome" constant="true">
    -          <speciesReference species="s_2_unspecified_location" constant="true">
    +          <speciesReference species="s_2_endoplasmic_reticulum" constant="true">
    -          <speciesReference species="s_2_unspecified_location" constant="true">
    +          <speciesReference species="s_2_endoplasmic_reticulum" constant="true">
    -          <layout:speciesGlyph layout:id="g_s_19" layout:species="s_2_unspecified_location" render:objectRole="compound">
    -            <layout:boundingBox>
    -              <layout:position layout:x="1217.2" layout:y="211.0"/>
    -              <layout:dimensions layout:width="75.6" layout:height="28.0"/>
    -            </layout:boundingBox>
    -          </layout:speciesGlyph>
    -          <layout:speciesGlyph layout:id="g_s_20" layout:species="s_5_golgi_apparatus" render:objectRole="compound">
    +          <layout:speciesGlyph layout:id="g_s_19" layout:species="s_5_golgi_apparatus" render:objectRole="compound">
    -          <layout:speciesGlyph layout:id="g_s_21" layout:species="s_2_unspecified_location" render:objectRole="compound">
    +          <layout:speciesGlyph layout:id="g_s_20" layout:species="s_2_lysosome" render:objectRole="compound">
    -          <layout:speciesGlyph layout:id="g_s_22" layout:species="s_2_medial_golgi" render:objectRole="compound">
    +          <layout:speciesGlyph layout:id="g_s_21" layout:species="s_2_medial_golgi" render:objectRole="compound">
    -          <layout:speciesGlyph layout:id="g_s_23" layout:species="s_8_medial_golgi" render:objectRole="compound">
    +          <layout:speciesGlyph layout:id="g_s_22" layout:species="s_8_medial_golgi" render:objectRole="compound">
    -          <layout:speciesGlyph layout:id="g_s_24" layout:species="s_11_medial_golgi" render:objectRole="compound">
    +          <layout:speciesGlyph layout:id="g_s_23" layout:species="s_11_medial_golgi" render:objectRole="compound">
    -          <layout:speciesGlyph layout:id="g_s_25" layout:species="s_27_medial_golgi" render:objectRole="complex">
    +          <layout:speciesGlyph layout:id="g_s_24" layout:species="s_27_medial_golgi" render:objectRole="complex">
    -          <layout:speciesGlyph layout:id="g_s_26" layout:species="s_4_unspecified_location" render:objectRole="compound">
    +          <layout:speciesGlyph layout:id="g_s_25" layout:species="s_4_unspecified_location" render:objectRole="compound">
    -          <layout:speciesGlyph layout:id="g_s_27" layout:species="s_22_unspecified_location" render:objectRole="complex">
### irinotecan.sbml: 410 differing lines
    -        <p>13 entities are listed under t2pw:unusedEntities in the model annotation, not declared as species: the paper names them but no reaction or transport uses them (or, if hasSpecies is true, not in the listed compartments).</p>
    +        <p>12 entities are listed under t2pw:unusedEntities in the model annotation, not declared as species: the paper names them but no reaction or transport uses them (or, if hasSpecies is true, not in the listed compartments).</p>
    -        <t2pw:unusedEntities count="13" note="entities no reaction or transport uses as a species; not declared as SBML species">
    -          <t2pw:entity name="irinotecan (CPT-11)" kind="compound" entityId="e_2" hasSpecies="true" unusedIn="blood">
    -            <t2pw:id label="db" source="db" matchType="legacy_pathwhiz_id_unverified" qualifier="bqbiol:isRelatedTo" db="chebi" id="CHEBI:105985"/>
    -            <t2pw:id label="db" source="db" matchType="legacy_pathwhiz_id_unverified" qualifier="bqbiol:isRelatedTo" db="kegg.compound" id="C16641"/>
    -            <t2pw:id label="db" source="db" matchType="legacy_pathwhiz_id_unverified" qualifier="bqbiol:isRelatedTo" db="hmdb" id="HMDB0014900"/>
    -            <t2pw:id label="db" source="db" matchType="legacy_pathwhiz_id_unverified" qualifier="bqbiol:isRelatedTo" db="pubchem.compound" id="60838"/>
    -            <t2pw:id label="db" source="db" matchType="legacy_pathwhiz_id_unverified" qualifier="bqbiol:isRelatedTo" db="cas" id="97682-44-5"/>
    -            <t2pw:id label="db" source="db" matchType="legacy_pathwhiz_id_unverified" qualifier="bqbiol:isRelatedTo" db="drugbank" id="DB00762"/>
    -          </t2pw:entity>
    +        <t2pw:unusedEntities count="12" note="entities no reaction or transport uses as a species; not declared as SBML species">
    +      <species id="s_2_blood" metaid="m_s_2_blood" name="irinotecan (CPT-11)" compartment="c_blood" hasOnlySubstanceUnits="false" boundaryCondition="false" constant="false" sboTerm="SBO:0000247">
    +        <notes>
    +          <body xmlns="http://www.w3.org/1999/xhtml">
    +            <p>compound: irinotecan (CPT-11) (provenance of the name: paper).</p>
    +            <p>Placed in blood and bile in the data; a step with no location of its own uses the place of the other participants of this step: blood.</p>
    +            <p>Synonyms: irinotecan (CPT-11), Irinotecan.</p>
    +          </body>
    +        </notes>
    +        <annotation>
    +          <rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#" xmlns:bqbiol="http://biomodels.net/biology-qualifiers/" xmlns:bqmodel="http://biomodels.net/model-qualifiers/">
    +            <rdf:Description rdf:about="#m_s_2_blood">
    +              <bqbiol:isRelatedTo>
    +                <rdf:Bag>
    +                  <rdf:li rdf:resource="https://identifiers.org/chebi/CHEBI:105985"/>
    +                  <rdf:li rdf:resource="https://identifiers.org/kegg.compound/C16641"/>
    +                  <rdf:li rdf:resource="https://identifiers.org/hmdb/HMDB0014900"/>
    +                  <rdf:li rdf:resource="https://identifiers.org/pubchem.compound/60838"/>
    +                  <rdf:li rdf:resource="https://identifiers.org/cas/97682-44-5"/>
    +                  <rdf:li rdf:resource="https://identifiers.org/drugbank/DB00762"/>
    +                </rdf:Bag>
    +              </bqbiol:isRelatedTo>
    +            </rdf:Description>
    +          </rdf:RDF>
    +          <t2pw:info>
    +            <t2pw:id label="db" source="db" matchType="legacy_pathwhiz_id_unverified" qualifier="bqbiol:isRelatedTo" db="chebi" id="CHEBI:105985"/>
    +            <t2pw:id label="db" source="db" matchType="legacy_pathwhiz_id_unverified" qualifier="bqbiol:isRelatedTo" db="kegg.compound" id="C16641"/>
    +            <t2pw:id label="db" source="db" matchType="legacy_pathwhiz_id_unverified" qualifier="bqbiol:isRelatedTo" db="hmdb" id="HMDB0014900"/>
    +            <t2pw:id label="db" source="db" matchType="legacy_pathwhiz_id_unverified" qualifier="bqbiol:isRelatedTo" db="pubchem.compound" id="60838"/>
### sour-taste.sbml: 18 differing lines
    -      <species id="s_4_unspecified_location" metaid="m_s_4_unspecified_location" name="OTOP1" compartment="c_unspecified_location" hasOnlySubstanceUnits="false" boundaryCondition="false" constant="false" sboTerm="SBO:0000252">
    +      <species id="s_4_type_iii_cells" metaid="m_s_4_type_iii_cells" name="OTOP1" compartment="c_type_iii_cells" hasOnlySubstanceUnits="false" boundaryCondition="false" constant="false" sboTerm="SBO:0000252">
    -            <p>Location not stated for this species; it sits in the unspecified-location compartment.</p>
    +            <p>Placed in apical (Type III cells) and apical membrane (Type III cells) in the data; a step with no location of its own uses the place all of them lie in: Type III cells.</p>
    -            <rdf:Description rdf:about="#m_s_4_unspecified_location">
    +            <rdf:Description rdf:about="#m_s_4_type_iii_cells">
    -          <modifierSpeciesReference species="s_4_unspecified_location" sboTerm="SBO:0000013"/>
    +          <modifierSpeciesReference species="s_4_type_iii_cells" sboTerm="SBO:0000013"/>
    -          <modifierSpeciesReference species="s_4_unspecified_location" sboTerm="SBO:0000013"/>
    +          <modifierSpeciesReference species="s_4_type_iii_cells" sboTerm="SBO:0000013"/>
    -          <modifierSpeciesReference species="s_4_unspecified_location" sboTerm="SBO:0000013"/>
    +          <modifierSpeciesReference species="s_4_type_iii_cells" sboTerm="SBO:0000013"/>
    -          <layout:speciesGlyph layout:id="g_s_3" layout:species="s_4_unspecified_location" render:objectRole="protein">
    +          <layout:speciesGlyph layout:id="g_s_3" layout:species="s_4_type_iii_cells" render:objectRole="protein">
    -          <layout:speciesGlyph layout:id="g_s_8" layout:species="s_4_unspecified_location" render:objectRole="protein">
    +          <layout:speciesGlyph layout:id="g_s_8" layout:species="s_4_type_iii_cells" render:objectRole="protein">
    -          <layout:speciesGlyph layout:id="g_s_11" layout:species="s_4_unspecified_location" render:objectRole="protein">
    +          <layout:speciesGlyph layout:id="g_s_11" layout:species="s_4_type_iii_cells" render:objectRole="protein">
