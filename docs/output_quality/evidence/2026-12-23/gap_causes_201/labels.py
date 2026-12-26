# AI-made labels (this job's agent, one reader, not blind). y = should be solid, n = right to dash, u = unclear.
# key: (row, step id)
GAP="""
fresh24_219 r5 y RhaB, E. coli P32171, RHEA:20117, written the right way
g_2 r62 y At GME Q93VR3, RHEA:63804
g_36 r11 u At PYD2 Q9FMP3 RHEA:16121 is real; uracil breakdown, maybe another pathway
g_36 r21 u At PAO1 RHEA:25804 is real; polyamine breakdown, maybe another pathway
fresh24_205 r42 y RIMKLA Q8IXN7; second glutamate added to NAAG
fresh24_205 r60 n RHEA:40039 takes 2 glutamate, the step takes 1
set32_s_galactose r29 u At invertases exist; no record names stachyose, no Rhea under the EC
pb36_32 r17 y E. coli FabI P0AEK4 (b1288 in the note)
pb36_21 r36 y PGM3 O95394 RHEA:23804
set32_s_pterin r20 n alkaline phosphatase, no At entry under EC 3.1.3.1
set32_s_pterin r21 y At FOLB1 Q9SF23 RHEA:10540
set32_s_omega3 r21 n elongation written as ATP plus CoA: wrong chemistry
g_81 r44 y At Q8RWT5 RHEA:18445; water on the wrong side and a wrong EC, loose chemistry rule
fresh24_208 r36 y CYP19A1 P11511 RHEA:38207
dev24_116 r24 y E. coli DeoD P0ABP8 RHEA:19805
pb36_5 r140 y human 5'-nucleotidases, RHEA:36167
set32_s_shikimate r53 y At DHQS Q8VYV7 RHEA:21968
pb36_15 r26 y CYP11A1 P05108, middle part of RHEA:35739
set32_s_glutathione r80 u PGLS O95336 RHEA:12556 is real; pentose phosphate pathway
pb36_12 r73 n KYAT side activity on cystathionine, RHEA:18121 is generic
pb36_35 r12 u PGM RHEA:23536 is real; written against the way this pathway runs
g_27 r15 n written as dehydration, this route needs the hydration
fresh24_207 r26 n phospholipid breakdown in a biosynthesis pathway
fresh24_207 r27 n phospholipid breakdown in a biosynthesis pathway
dev24_108 r52 y PMM2 O15305 RHEA:11140
fresh24_202 r16 n no human enzyme under EC 1.5.3.10
fresh24_202 r17 n repeat of r12, already solid
fresh24_202 r20 n no human enzyme under EC 2.1.1.157/161/162
dev24_116 r18 n no E. coli adenosine kinase under EC 2.7.1.20
"""
CTL="""
dev24_112 r35 n alanine transaminase, another pathway
g_66 r10 n At CPA, putrescine synthesis, another pathway
dev24_106 r73 u sirtuin by-product deacetylation
g_24 r12 u invertase, maybe supply of glucitol synthesis
g_76 r34 n acetyl-CoA synthetase, another pathway
pb36_17 r105 n CDP-ethanolamine synthesis, another pathway
dev24_108 r53 n pyruvate kinase written backwards
dev24_115 r53 n pyruvate formate lyase written backwards
g_85 r57 n sirtuin by-product, no At entry under the EC
dev24_106 r74 n citric acid cycle
g_81 r46 n salvage written backwards
dev24_106 r76 u ribose phosphate mutase, maybe another pathway
pb36_12 r72 u cysteine breakdown, maybe another pathway
g_85 r55 n ribokinase, another pathway
g_72 r44 u PRPP synthesis, upstream supply
pb36_12 r75 n NFS1 sulfur transfer, another pathway
dev24_112 r34 u thiol methyltransferase on selenocysteine not shown by the Rhea record
set32_s_histamine r13 n not a histidine step
fresh24_203 r41 n CPS1, urea cycle
set32_s_cysteine r47 u GCLC side reaction with 2-aminobutanoate
dev24_115 r7 y E. coli alaA P0A959 RHEA:19453
g_3 r34 n trehalose, another pathway
g_43 r35 n glutathione breakdown in a biosynthesis pathway
g_36 r17 n CoA synthesis, past the product
pb36_32 r7 n biotin use, past the product
fresh24_205 r40 y NAALAD2 Q9Y3Q0 RHEA:68356
set32_s_cysteine r45 u 2-aminobutanoate transamination, BCAT records name other substrates
fresh24_203 r53 u CAD Q: feeds pyrimidine synthesis
pb36_17 r99 n phosphatidylcholine synthesis, another pathway
g_98 r7 n no At enzyme or EC
dev24_109 r46 u no reviewed human enzyme under EC 1.3.1.84
set32_s_creatine r11 n breakdown to creatinine in a biosynthesis pathway
pb36_6 r84 n sarcosine oxidation, another pathway
g_93 r3 n glutathione breakdown in a biosynthesis pathway
g_21 r11 n glutamate synthesis, another pathway
g_21 r10 n glutamate synthesis, another pathway
g_77 r25 n product is not a real molecule
g_21 r8 u glutamine synthesis with AMP instead of ADP, upstream supply
g_68 r44 n purine breakdown
set32_s_pterin r22 u ADC lyase, folate branch
dev24_115 r50 n written backwards
g_88 r20 n allantoin breakdown
dev24_115 r45 u held by the R00220 ruling
"""
def parse(t): return {(a[0],a[1]):(a[2]," ".join(a[3:])) for a in (l.split() for l in t.strip().split("\n"))}
GAP,CTL=parse(GAP),parse(CTL)
