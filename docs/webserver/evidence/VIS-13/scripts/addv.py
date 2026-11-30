import json
p = "C:/t/vis13-work/scripts/verdicts.json"
d = json.load(open(p, encoding="utf-8"))
right = ['(R)-2,3-dihydroxy-3-methylbutanoate|7699', '(R)-2,3-dihydroxy-3-methylpentanoate|7698', '11-deoxycorticosterone|10', '11-deoxycortisol|9', '17α-hydroxyprogesterone|273', '2,3-dihydro-2,3-dihydroxybenzoate|40770', '3,4-dihydroxy-2-butanone 4-phosphate|42619', '5-HT|178', 'CDP-d-glucose|1862', 'CTP|57', 'CoA-SH|1099', 'CoA|1099', 'GDP|936', 'GTP|986', 'Kdo|57926', 'ManNAc|883', 'N-methylpyrrolinium|41153', 'Neu5Ac|155', 'O-phosphoserine|186', 'O2|1065', 'PRPP|190', 'S-adenosyl-L-homocysteine|749', 'UDP-GlcNAc|196', 'UDP-Glc|193', 'UDP-glucose|193', 'UDP|201', 'aminolevulinic acid|894', 'ferric-enterobactin complex|41655', 'gamma-butyrobetaine|899', 'geranylgeranyl pyrophosphate|2145', 'hydroxymethylglutaryl-CoA|1063', 'laurate|497', 'p-coumaroyl-CoA|41674', 'piperonylic acid|13710', 'thiamine diphosphate|1060', 'α-ketoglutarate|134', 'δ-aminolevulinic acid|894']
for k in right:
    d["pathbank"].setdefault(k, ["right", "same compound; agrees through a PathBank synonym"])
json.dump(d, open(p, "w", encoding="utf-8"), indent=0, ensure_ascii=False)
