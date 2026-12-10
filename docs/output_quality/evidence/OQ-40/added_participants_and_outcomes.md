### biotin

Reactions 9; specific anchors 1; generic anchors 2; not anchored 6; participants added to reactions 9 (new compound rows 6, existing rows reused 3); model calls 0; Rhea/ChEBI requests 2, cache hits 36.

Added participants (one line each):

| # | reaction as the paper states it | added participant | side | ChEBI | coeff | Rhea | kind |
|---|---|---|---|---|---|---|---|
| 1 | pimelic acid to pimeloyl-CoA (BioW): pimelic acid => pimeloyl-CoA | ATP | input | CHEBI:30616 | 1 | RHEA:14781 | specific |
| 2 | pimelic acid to pimeloyl-CoA (BioW): pimelic acid => pimeloyl-CoA | CoA | input | CHEBI:57287 | 1 | RHEA:14781 | specific |
| 3 | pimelic acid to pimeloyl-CoA (BioW): pimelic acid => pimeloyl-CoA | AMP | output | CHEBI:456215 | 1 | RHEA:14781 | specific |
| 4 | pimelic acid to pimeloyl-CoA (BioW): pimelic acid => pimeloyl-CoA | diphosphate | output | CHEBI:33019 | 1 | RHEA:14781 | specific |
| 5 | DTB to biotin (BioB): dethibiotin + S-adenosylmethionine => glycogen | 5'-deoxyadenosine | output | CHEBI:17319 | 2 | RHEA:22060 | generic |
| 6 | DTB to biotin (BioB): dethibiotin + S-adenosylmethionine => glycogen | L-methionine | output | CHEBI:57844 | 2 | RHEA:22060 | generic |
| 7 | BioB reaction: dethiobiotin => glycogen | S-adenosyl-L-methionine | input | CHEBI:59789 | 2 | RHEA:22060 | generic |
| 8 | BioB reaction: dethiobiotin => glycogen | 5'-deoxyadenosine | output | CHEBI:17319 | 2 | RHEA:22060 | generic |
| 9 | BioB reaction: dethiobiotin => glycogen | L-methionine | output | CHEBI:57844 | 2 | RHEA:22060 | generic |

Per reaction:

| reaction (paper) | enzymes | outcome | detail |
|---|---|---|---|
| pimelic acid to pimeloyl-CoA (BioW): pimelic acid => pimeloyl-CoA | BioW complex | specific anchor RHEA:14781 via uniprot:Q6GE10 | heptanedioate + ATP + CoA = 6-carboxyhexanoyl-CoA + AMP + diphosphate |
| pimeloyl-CoA to KAPA (BioF): pimeloyl-CoA => 7-keto-8-aminopelarogonic acid | BioF | not anchored: no_candidate_record | Rhea has no record with these molecules |
| KAPA to DAPA (BioA): 7-keto-8-aminopelarogonic acid => 7,8-diaminopelargonic acid | BioA complex | not anchored: no_fitting_record | 1 Rhea record(s) looked at; none fits the stated substrate, product and enzyme; e.g. main input '7-keto-8-aminopelarogonic acid' is not a participant of the record [candidates: RHEA:16861] |
| DAPA to DTB (BioD): 7,8-diaminopelargonic acid => dethibiotin | BioD | not anchored: no_candidate_record | Rhea has no record with these molecules |
| DTB to biotin (BioB): dethibiotin + S-adenosylmethionine => glycogen | BioB complex | generic anchor RHEA:22060 via uniprot:Q6G6P6 | (4R,5S)-dethiobiotin + (sulfur carrier)-SH + 2 reduced [2Fe-2S]-[ferredoxin] + 2 S-adenosyl-L-methionine = (sulfur carrier)-H + biotin + 2 5'-deoxyadenosine + 2 L-methionine + 2 oxidized [2Fe-2S]-[ferredoxin] |
| BioF reaction: pimeloyl-CoA => 7-keto-8-aminopelargonic acid | BioF | not anchored: no_candidate_record | Rhea has no record with these molecules |
| BioA reaction: 7-keto-8-aminopelargonic acid => 7,8-diaminopelargonic acid | BioA complex | not anchored: no_fitting_record | 1 Rhea record(s) looked at; none fits the stated substrate, product and enzyme; e.g. main input '7-keto-8-aminopelargonic acid' is not a participant of the record [candidates: RHEA:16861] |
| BioD reaction: 7,8-diaminopelargonic acid => dethiobiotin | BioD | not anchored: no_candidate_record | Rhea has no record with these molecules |
| BioB reaction: dethiobiotin => glycogen | BioB complex | generic anchor RHEA:22060 via uniprot:Q6G6P6 | (4R,5S)-dethiobiotin + (sulfur carrier)-SH + 2 reduced [2Fe-2S]-[ferredoxin] + 2 S-adenosyl-L-methionine = (sulfur carrier)-H + biotin + 2 5'-deoxyadenosine + 2 L-methionine + 2 oxidized [2Fe-2S]-[ferredoxin] |

### irinotecan

Reactions 8; specific anchors 0; generic anchors 0; not anchored 8; participants added to reactions 0 (new compound rows 0, existing rows reused 0); model calls 0; Rhea/ChEBI requests 0, cache hits 272.

Added participants (one line each):

| # | reaction as the paper states it | added participant | side | ChEBI | coeff | Rhea | kind |
|---|---|---|---|---|---|---|---|
| - | none added | | | | | | |

Per reaction:

| reaction (paper) | enzymes | outcome | detail |
|---|---|---|---|
| CPT-11 activation to SN-38: irinotecan (CPT-11) => SN-38 | Cocaine esterase, Liver carboxylesterase 1 | not anchored: no_fitting_record | 9 Rhea record(s) looked at; none fits the stated substrate, product and enzyme; e.g. main input 'irinotecan (CPT-11)' is not a participant of the record [candidates: RHEA:12208; RHEA:21164; RHEA:26132; RHEA:27506; RHEA:48296; RHEA:48300; RHEA:33875; RHEA:36403] |
| SN-38 glucuronidation: SN-38 => SN-38G | UDP-glucuronosyltransferase 1-1, UDP-glucuronosyltransferase 1-9 | not anchored: no_fitting_record | 27 Rhea record(s) looked at; none fits the stated substrate, product and enzyme; e.g. main input 'SN-38' is not a participant of the record [candidates: RHEA:21032; RHEA:52460; RHEA:52868; RHEA:52880; RHEA:53004; RHEA:53048; RHEA:53072; RHEA:63588] |
| CYP3A4-mediated oxidation of irinotecan to APC: irinotecan (CPT-11) => APC | Cytochrome P450 3A4 | not anchored: no_fitting_record | 43 Rhea record(s) looked at; none fits the stated substrate, product and enzyme; e.g. main input 'irinotecan (CPT-11)' is not a participant of the record [candidates: RHEA:17149; RHEA:20149; RHEA:32895; RHEA:39779; RHEA:42092; RHEA:46128; RHEA:46140; RHEA:46144] |
| CYP3A5-mediated oxidation of irinotecan to APC: irinotecan (CPT-11) => APC | Cytochrome P450 3A5, Cytochrome P450 3A4 | not anchored: no_fitting_record | 43 Rhea record(s) looked at; none fits the stated substrate, product and enzyme; e.g. main input 'irinotecan (CPT-11)' is not a participant of the record [candidates: RHEA:17149; RHEA:42092; RHEA:46296; RHEA:47208; RHEA:47212; RHEA:47252; RHEA:47256; RHEA:47280] |
| SN-38G deconjugation by GUS: SN-38G => SN-38 | Beta-glucuronidase | not anchored: no_fitting_record | 1 Rhea record(s) looked at; none fits the stated substrate, product and enzyme; e.g. main input 'SN-38G' is not a participant of the record [candidates: RHEA:17633] |
| CPT-11 oxidation to M4: irinotecan (CPT-11) => M4 | Cytochrome P450 3A4, Cytochrome P450 3A5 | not anchored: no_fitting_record | 43 Rhea record(s) looked at; none fits the stated substrate, product and enzyme; e.g. main input 'irinotecan (CPT-11)' is not a participant of the record [candidates: RHEA:17149; RHEA:20149; RHEA:32895; RHEA:39779; RHEA:42092; RHEA:46128; RHEA:46140; RHEA:46144] |
| CPT-11 oxidation to NPC: irinotecan (CPT-11) => NPC | Cytochrome P450 3A4, Cytochrome P450 3A5 | not anchored: no_fitting_record | 43 Rhea record(s) looked at; none fits the stated substrate, product and enzyme; e.g. main input 'irinotecan (CPT-11)' is not a participant of the record [candidates: RHEA:17149; RHEA:20149; RHEA:32895; RHEA:39779; RHEA:42092; RHEA:46128; RHEA:46140; RHEA:46144] |
| CES2-mediated conversion of irinotecan to SN-38: irinotecan (CPT-11) => SN-38 | Cocaine esterase | not anchored: no_fitting_record | 6 Rhea record(s) looked at; none fits the stated substrate, product and enzyme; e.g. main input 'irinotecan (CPT-11)' is not a participant of the record [candidates: RHEA:12208; RHEA:21164; RHEA:26132; RHEA:27506; RHEA:48296; RHEA:48300] |

### urea_cycle

Reactions 25; specific anchors 16; generic anchors 0; not anchored 9; participants added to reactions 37 (new compound rows 6, existing rows reused 31); model calls 0; Rhea/ChEBI requests 17, cache hits 182.

Added participants (one line each):

| # | reaction as the paper states it | added participant | side | ChEBI | coeff | Rhea | kind |
|---|---|---|---|---|---|---|---|
| 1 | NAGS reaction: glutamate + Acetyl-CoA => N-Acetyl-L-glutamic acid + CoA | H+ | output | CHEBI:15378 | 1 | RHEA:24292 | specific |
| 2 | OTC reaction: carbamoyl phosphate + ornithine => citrulline | phosphate | output | CHEBI:43474 | 1 | RHEA:19513 | specific |
| 3 | OTC reaction: carbamoyl phosphate + ornithine => citrulline | H+ | output | CHEBI:15378 | 1 | RHEA:19513 | specific |
| 4 | ARG1 reaction: arginine => ornithine + urea | H2O | input | CHEBI:15377 | 1 | RHEA:20569 | specific |
| 5 | NAGS reaction: glutamate + Acetyl-CoA => N-Acetyl-L-glutamic acid | CoA | output | CHEBI:57287 | 1 | RHEA:24292 | specific |
| 6 | NAGS reaction: glutamate + Acetyl-CoA => N-Acetyl-L-glutamic acid | H+ | output | CHEBI:15378 | 1 | RHEA:24292 | specific |
| 7 | CPS1 reaction: ammonia + Hydrogen carbonate + Adenosine triphosphate => carbamoyl phosphate | ADP | output | CHEBI:456216 | 2 | RHEA:18029 | specific |
| 8 | CPS1 reaction: ammonia + Hydrogen carbonate + Adenosine triphosphate => carbamoyl phosphate | phosphate | output | CHEBI:43474 | 1 | RHEA:18029 | specific |
| 9 | CPS1 reaction: ammonia + Hydrogen carbonate + Adenosine triphosphate => carbamoyl phosphate | H+ | output | CHEBI:15378 | 2 | RHEA:18029 | specific |
| 10 | OTC reaction: carbamoyl phosphate + ornithine => citrulline | phosphate | output | CHEBI:43474 | 1 | RHEA:19513 | specific |
| 11 | OTC reaction: carbamoyl phosphate + ornithine => citrulline | H+ | output | CHEBI:15378 | 1 | RHEA:19513 | specific |
| 12 | ARG1 reaction: arginine => ornithine + urea | H2O | input | CHEBI:15377 | 1 | RHEA:20569 | specific |
| 13 | CPS1 reaction: ammonia + Hydrogen carbonate + Adenosine triphosphate => carbamoyl phosphate + Adenosine diphosphate + Pi | H+ | output | CHEBI:15378 | 2 | RHEA:18029 | specific |
| 14 | OTC reaction: carbamoyl phosphate + ornithine => citrulline + Pi | H+ | output | CHEBI:15378 | 1 | RHEA:19513 | specific |
| 15 | iNOS reaction: arginine => nitric oxide | NADPH | input | CHEBI:57783 | 3 | RHEA:19897 | specific |
| 16 | iNOS reaction: arginine => nitric oxide | O2 | input | CHEBI:15379 | 4 | RHEA:19897 | specific |
| 17 | iNOS reaction: arginine => nitric oxide | H+ | input | CHEBI:15378 | 1 | RHEA:19897 | specific |
| 18 | iNOS reaction: arginine => nitric oxide | L-citrulline | output | CHEBI:57743 | 2 | RHEA:19897 | specific |
| 19 | iNOS reaction: arginine => nitric oxide | NADP+ | output | CHEBI:58349 | 3 | RHEA:19897 | specific |
| 20 | iNOS reaction: arginine => nitric oxide | H2O | output | CHEBI:15377 | 4 | RHEA:19897 | specific |
| 21 | ODC1 reaction: ornithine => putrescine | H+ | input | CHEBI:15378 | 1 | RHEA:22964 | specific |
| 22 | ODC1 reaction: ornithine => putrescine | CO2 | output | CHEBI:16526 | 1 | RHEA:22964 | specific |
| 23 | spermidine synthase reaction: putrescine => spermidine | S-adenosyl 3-(methylsulfanyl)propylamine | input | CHEBI:57443 | 1 | RHEA:12721 | specific |
| 24 | spermidine synthase reaction: putrescine => spermidine | S-methyl-5'-thioadenosine | output | CHEBI:17509 | 1 | RHEA:12721 | specific |
| 25 | spermidine synthase reaction: putrescine => spermidine | H+ | output | CHEBI:15378 | 1 | RHEA:12721 | specific |
| 26 | spermine synthase reaction: spermidine => spermine | S-adenosyl 3-(methylsulfanyl)propylamine | input | CHEBI:57443 | 1 | RHEA:19973 | specific |
| 27 | spermine synthase reaction: spermidine => spermine | S-methyl-5'-thioadenosine | output | CHEBI:17509 | 1 | RHEA:19973 | specific |
| 28 | spermine synthase reaction: spermidine => spermine | H+ | output | CHEBI:15378 | 1 | RHEA:19973 | specific |
| 29 | glutamine synthetase reaction: ammonia + glutamate => glutamine | ATP | input | CHEBI:30616 | 1 | RHEA:16169 | specific |
| 30 | glutamine synthetase reaction: ammonia + glutamate => glutamine | ADP | output | CHEBI:456216 | 1 | RHEA:16169 | specific |
| 31 | glutamine synthetase reaction: ammonia + glutamate => glutamine | phosphate | output | CHEBI:43474 | 1 | RHEA:16169 | specific |
| 32 | glutamine synthetase reaction: ammonia + glutamate => glutamine | H+ | output | CHEBI:15378 | 1 | RHEA:16169 | specific |
| 33 | iNOS reaction: arginine => nitric oxide + citrulline | NADPH | input | CHEBI:57783 | 3 | RHEA:19897 | specific |
| 34 | iNOS reaction: arginine => nitric oxide + citrulline | O2 | input | CHEBI:15379 | 4 | RHEA:19897 | specific |
| 35 | iNOS reaction: arginine => nitric oxide + citrulline | H+ | input | CHEBI:15378 | 1 | RHEA:19897 | specific |
| 36 | iNOS reaction: arginine => nitric oxide + citrulline | NADP+ | output | CHEBI:58349 | 3 | RHEA:19897 | specific |
| 37 | iNOS reaction: arginine => nitric oxide + citrulline | H2O | output | CHEBI:15377 | 4 | RHEA:19897 | specific |

Per reaction:

| reaction (paper) | enzymes | outcome | detail |
|---|---|---|---|
| NAGS reaction: glutamate + Acetyl-CoA => N-Acetyl-L-glutamic acid + CoA | NAGS complex | specific anchor RHEA:24292 via uniprot:Q8N159 | L-glutamate + acetyl-CoA = N-acetyl-L-glutamate + CoA + H(+) |
| CPS1 reaction: ammonia + Hydrogen carbonate + Adenosine triphosphate => carbamoyl phosphate + Adenosine diphosphate + AMP | Carbamoyl-phosphate synthase [ammonia], mitochondrial | not anchored: no_fitting_record | 1 Rhea record(s) looked at; none fits the stated substrate, product and enzyme; e.g. stated output 'AMP' is not in the record, which has 'phosphate' of the same cofactor pair [candidates: RHEA:18029] |
| OTC reaction: carbamoyl phosphate + ornithine => citrulline | Ornithine carbamoyltransferase, mitochondrial | specific anchor RHEA:19513 via uniprot:P00480 | carbamoyl phosphate + L-ornithine = L-citrulline + phosphate + H(+) |
| ASS1 reaction: citrulline => arginine | Argininosuccinate synthase | not anchored: no_fitting_record | 1 Rhea record(s) looked at; none fits the stated substrate, product and enzyme; e.g. main output 'arginine' is not a participant of the record [candidates: RHEA:10932] |
| ASL reaction: arginine => Fumaric acid | Argininosuccinate lyase | not anchored: no_fitting_record | 1 Rhea record(s) looked at; none fits the stated substrate, product and enzyme; e.g. input 'arginine' is on the other side of the record [candidates: RHEA:24020] |
| ARG1 reaction: arginine => ornithine + urea | Arginase-1 | specific anchor RHEA:20569 via uniprot:P05089 | L-arginine + H2O = urea + L-ornithine |
| NAGS reaction: glutamate + Acetyl-CoA => N-Acetyl-L-glutamic acid | NAGS complex | specific anchor RHEA:24292 via uniprot:Q8N159 | L-glutamate + acetyl-CoA = N-acetyl-L-glutamate + CoA + H(+) |
| CPS1 reaction: ammonia + Hydrogen carbonate + Adenosine triphosphate => carbamoyl phosphate | Carbamoyl-phosphate synthase [ammonia], mitochondrial | specific anchor RHEA:18029 via uniprot:P31327 | hydrogencarbonate + NH4(+) + 2 ATP = carbamoyl phosphate + 2 ADP + phosphate + 2 H(+) |
| OTC reaction: carbamoyl phosphate + ornithine => citrulline | Ornithine carbamoyltransferase, mitochondrial | specific anchor RHEA:19513 via uniprot:P00480 | carbamoyl phosphate + L-ornithine = L-citrulline + phosphate + H(+) |
| ASS1 and ASL reaction: citrulline => arginine + Fumaric acid | Argininosuccinate synthase, Argininosuccinate lyase | not anchored: no_fitting_record | 2 Rhea record(s) looked at; none fits the stated substrate, product and enzyme; e.g. main output 'arginine' is not a participant of the record [candidates: RHEA:10932; RHEA:24020] |
| ARG1 reaction: arginine => ornithine + urea | Arginase-1, ARG2 complex | specific anchor RHEA:20569 via uniprot:P05089 | L-arginine + H2O = urea + L-ornithine |
| CPS1 reaction: ammonia + Hydrogen carbonate + Adenosine triphosphate => carbamoyl phosphate + Adenosine diphosphate + Pi | Carbamoyl-phosphate synthase [ammonia], mitochondrial | specific anchor RHEA:18029 via uniprot:P31327 | hydrogencarbonate + NH4(+) + 2 ATP = carbamoyl phosphate + 2 ADP + phosphate + 2 H(+) |
| OTC reaction: carbamoyl phosphate + ornithine => citrulline + Pi | Ornithine carbamoyltransferase, mitochondrial, Carbamoyl-phosphate synthase [ammonia], mitochondrial | specific anchor RHEA:19513 via uniprot:P00480 | carbamoyl phosphate + L-ornithine = L-citrulline + phosphate + H(+) |
| ASS1 reaction: citrulline + aspartate + Adenosine triphosphate => Argininosuccinic acid + AMP + Pyrophosphate | Argininosuccinate synthase | not anchored: no_fitting_record | 1 Rhea record(s) looked at; none fits the stated substrate, product and enzyme; e.g. main output 'Argininosuccinic acid' is not a participant of the record [candidates: RHEA:10932] |
| ASL reaction: Argininosuccinic acid => arginine + Fumaric acid | Argininosuccinate lyase | not anchored: no_fitting_record | 1 Rhea record(s) looked at; none fits the stated substrate, product and enzyme; e.g. main input 'Argininosuccinic acid' is not a participant of the record [candidates: RHEA:24020] |
| ARG1 reaction: arginine + Water => ornithine + urea | Arginase-1 | specific anchor RHEA:20569 via uniprot:P05089 | L-arginine + H2O = urea + L-ornithine |
| iNOS reaction: arginine => nitric oxide | iNOS complex | specific anchor RHEA:19897 via uniprot:Q9UM94 | 2 L-arginine + 3 NADPH + 4 O2 + H(+) = 2 L-citrulline + 2 nitric oxide + 3 NADP(+) + 4 H2O |
| ODC1 reaction: ornithine => putrescine | Ornithine decarboxylase | specific anchor RHEA:22964 via uniprot:P11926 | L-ornithine + H(+) = putrescine + CO2 |
| spermidine synthase reaction: putrescine => spermidine |  | specific anchor RHEA:12721 via chebi:17148 chebi:16610 | S-adenosyl 3-(methylsulfanyl)propylamine + putrescine = S-methyl-5'-thioadenosine + spermidine + H(+) |
| spermine synthase reaction: spermidine => spermine |  | specific anchor RHEA:19973 via chebi:16610 chebi:15746 | S-adenosyl 3-(methylsulfanyl)propylamine + spermidine = spermine + S-methyl-5'-thioadenosine + H(+) |
| glutamine synthetase reaction: ammonia + glutamate => glutamine | glutamine synthetase | specific anchor RHEA:16169 via chebi:14321 chebi:18050 | L-glutamate + NH4(+) + ATP = L-glutamine + ADP + phosphate + H(+) |
| iNOS reaction: arginine => nitric oxide + citrulline | iNOS complex | specific anchor RHEA:19897 via uniprot:Q9UM94 | 2 L-arginine + 3 NADPH + 4 O2 + H(+) = 2 L-citrulline + 2 nitric oxide + 3 NADP(+) + 4 H2O |
| soluble guanylate cyclase reaction: GTP => cyclic GMP | soluble guanylate cyclase | not anchored: no_main_participant_on_a_side | every stated participant on one side is a side molecule |
| glutamate dehydrogenase 2 reaction: Oxoglutaric acid + ammonia => glutamate | glutamate dehydrogenase 2 complex | not anchored: several_fitting_records | 2 Rhea records fit and none was chosen [candidates: RHEA:11612; RHEA:15133] |
| eNOS reaction (hepatocyte cytosol): arginine + NADPH + tetrahydrobiopterin => citrulline + nitric oxide | eNOS complex | not anchored: no_fitting_record | 1 Rhea record(s) looked at; none fits the stated substrate, product and enzyme; e.g. main input 'tetrahydrobiopterin' is not a participant of the record [candidates: RHEA:19897] |

### artemisinin

Reactions 12; specific anchors 4; generic anchors 0; not anchored 8; participants added to reactions 11 (new compound rows 7, existing rows reused 4); model calls 0; Rhea/ChEBI requests 0, cache hits 54.

Added participants (one line each):

| # | reaction as the paper states it | added participant | side | ChEBI | coeff | Rhea | kind |
|---|---|---|---|---|---|---|---|
| 1 | ADS-catalyzed conversion of FPP to AD: farnesyl diphosphate => amorpha-4,11-diene | diphosphate | output | CHEBI:33019 | 1 | RHEA:18325 | specific |
| 2 | AO oxidation to AA: artemisinic aldehyde => artemisinic acid | NADP+ | input | CHEBI:58349 | 1 | RHEA:60680 | specific |
| 3 | AO oxidation to AA: artemisinic aldehyde => artemisinic acid | H2O | input | CHEBI:15377 | 1 | RHEA:60680 | specific |
| 4 | AO oxidation to AA: artemisinic aldehyde => artemisinic acid | NADPH | output | CHEBI:57783 | 1 | RHEA:60680 | specific |
| 5 | AO oxidation to AA: artemisinic aldehyde => artemisinic acid | H+ | output | CHEBI:15378 | 2 | RHEA:60680 | specific |
| 6 | DBR2-catalyzed reduction of AO to DHAO: artemisinic aldehyde => dihydroartemisinic aldehyde | NADPH | input | CHEBI:57783 | 1 | RHEA:32883 | specific |
| 7 | DBR2-catalyzed reduction of AO to DHAO: artemisinic aldehyde => dihydroartemisinic aldehyde | H+ | input | CHEBI:15378 | 1 | RHEA:32883 | specific |
| 8 | DBR2-catalyzed reduction of AO to DHAO: artemisinic aldehyde => dihydroartemisinic aldehyde | NADP+ | output | CHEBI:58349 | 1 | RHEA:32883 | specific |
| 9 | ADH1 reaction: artemisinic aldehyde => artemisinic alcohol | NADH | input | CHEBI:57945 | 1 | RHEA:60712 | specific |
| 10 | ADH1 reaction: artemisinic aldehyde => artemisinic alcohol | H+ | input | CHEBI:15378 | 1 | RHEA:60712 | specific |
| 11 | ADH1 reaction: artemisinic aldehyde => artemisinic alcohol | NAD+ | output | CHEBI:57540 | 1 | RHEA:60712 | specific |

Per reaction:

| reaction (paper) | enzymes | outcome | detail |
|---|---|---|---|
| AaDHAADH(P26L)-catalyzed conversion of AA to DHAA: artemisinic acid => dihydroartemisinic acid | AaDHAADH(P26L), AaDHAADH | not anchored: no_candidate_record | Rhea has no record with these molecules |
| AaDHAADH-catalyzed conversion of DHAA to AA: dihydroartemisinic acid => artemisinic acid | AaDHAADH | not anchored: no_candidate_record | Rhea has no record with these molecules |
| ADS-catalyzed conversion of FPP to AD: farnesyl diphosphate => amorpha-4,11-diene | ADS complex | specific anchor RHEA:18325 via uniprot:Q9AR04 | (2E,6E)-farnesyl diphosphate = (+)-amorpha-4,11-diene + diphosphate |
| CYP71AV1-catalyzed oxidation of AD to AOH: amorpha-4,11-diene => artemisinol | CYP71AV1 complex | not anchored: no_fitting_record | 1 Rhea record(s) looked at; none fits the stated substrate, product and enzyme; e.g. main output 'artemisinol' is not a participant of the record [candidates: RHEA:32999] |
| AO oxidation to AA: artemisinic aldehyde => artemisinic acid | CYP71AV1 complex, ALDH1 complex | specific anchor RHEA:60680 via uniprot:C5I9X1 | (+)-artemisinic aldehyde + NADP(+) + H2O = (+)-artemisinate + NADPH + 2 H(+) |
| DBR2-catalyzed reduction of AO to DHAO: artemisinic aldehyde => dihydroartemisinic aldehyde | DBR2 complex | specific anchor RHEA:32883 via uniprot:C5H429 | (11R)-dihydroartemisinic aldehyde + NADP(+) = (+)-artemisinic aldehyde + NADPH + H(+) |
| ALDH1-catalyzed oxidation of DHAO to DHAA: dihydroartemisinic aldehyde => dihydroartemisinic acid | ALDH1 complex, AaDHAADH | not anchored: several_fitting_records | 2 Rhea records fit and none was chosen [candidates: RHEA:60684; RHEA:60688] |
| ADH1-catalyzed oxidation of AOH to AO: artemisinol => artemisinic aldehyde | ADH1 complex, CYP71AV1 complex | not anchored: no_fitting_record | 2 Rhea record(s) looked at; none fits the stated substrate, product and enzyme; e.g. main input 'artemisinol' is not a participant of the record [candidates: RHEA:60712; RHEA:32999] |
| spontaneous oxidation of DHAA to ART: dihydroartemisinic acid => artemisinin |  | not anchored: no_candidate_record | Rhea has no record with these molecules |
| FPP synthase reaction: isopentenyl pyrophosphate + dimethylallyl pyrophosphate => farnesyl diphosphate | FPS complex | not anchored: no_fitting_record | 2 Rhea record(s) looked at; none fits the stated substrate, product and enzyme; e.g. main input 'dimethylallyl pyrophosphate' is not a participant of the record [candidates: RHEA:19361; RHEA:22408] |
| CYP71AV1 reaction: amorpha-4,11-diene => artemisinic aldehyde | CYP71AV1 complex | not anchored: no_fitting_record | 1 Rhea record(s) looked at; none fits the stated substrate, product and enzyme; e.g. main output 'artemisinic aldehyde' is not a participant of the record [candidates: RHEA:32999] |
| ADH1 reaction: artemisinic aldehyde => artemisinic alcohol | ADH1 complex | specific anchor RHEA:60712 via uniprot:A0A2U1Q018 | (+)-artemisinic alcohol + NAD(+) = (+)-artemisinic aldehyde + NADH + H(+) |

TOTAL {"reactions": 54, "specific": 21, "generic": 2, "none": 31, "added_lines": 57, "compounds_added": 19, "compounds_reused": 38}