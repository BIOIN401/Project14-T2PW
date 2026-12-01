"""VIS-16 eye verdicts (written by hand after reading each row's name, short name, synonyms and the competing rows in
rows.txt / probe_rows.py output). right = the short name denotes this row's compound; wrong = it conventionally denotes
a DIFFERENT compound (and not this one); amb = a PathBank-generated label (truncation / initialism) with no
conventional meaning, or one used for this compound and others alike. Rows not listed in RIGHT / WRONG of the
260-row audit set are amb. usage: make_verdicts.py ROWS.json OUT.json"""
import json, sys

RIGHT = {
    135: "PAA = phenylacetic acid", 188: "S1P = sphingosine 1-phosphate (d18:1, the canonical one)",
    382: "4-HBA = 4-hydroxybenzoic acid", 505: "Ara = arabinose (IUPAC sugar symbol)", 592: "Malate = malic acid",
    813: "dR5P = deoxyribose 5-phosphate", 877: "2-AA = 2-aminobenzoic acid (anthranilic acid; glycan label)",
    1120: "lipoate = lipoic acid", 1221: "THFA = tetrahydrofolic acid", 1849: "D-Glu = D-glutamate",
    7742: "APC row 40679 is the same compound (KEGG C16542 aminopropylcadaverine)", 11888: "C3G = cyanidin 3-glucoside",
    22689: "M3G = morphine-3-glucuronide", 22690: "M6G = morphine-6-glucuronide", 40092: "2HG = 2-hydroxyglutarate",
    40521: "EDDP = the methadone metabolite", 40694: "L-aa = L-amino acid", 40705: "FA = fatty acid",
    40941: "bDF6P = beta-D-fructofuranose 6-phosphate (shared only with beta-D-fructose 6-phosphate, the same)",
    40945: "DT6P = D-tagatose 6-phosphate (shared only with D-tagatose 6-phosphate, the same)",
    40961: "LR1P = L-rhamnulose 1-phosphate", 40965: "aLF = alpha-L-fucose (shared only with alpha-L-fucose, the same)",
    57925: "DA5P = D-arabinose 5-phosphate (owner 7308 is the same compound)",
    # probe rows outside the 260 (curated, short name not a PathBank synonym, neither owned nor shared)
    134: "AKG = 2-oxoglutarate", 82: "GlcA = glucuronic acid", 500: "Gln = glutamine", 111: "Man = mannose",
    106: "Pro = proline", 164: "Pyr = pyruvate",
    1987: "alphaR5P = alpha-ribazole 5'-phosphate, its own abbreviation (review round 1: the alpha was lost when I read the label)",
}
WRONG = {
    42: "LIN is not acetoacetate (PathBank: a retinol synonym)", 274: "DMC = dimethyl carbonate",
    395: "Glu = glutamate, not glucose (Glc)", 504: "G1P = glucose 1-phosphate (galactose: Gal1P)",
    613: "Q = queuosine / glutamine / CoQ; pseudouridine is psi", 717: "1-MHis = 1-methylhistidine, not methylhistamine",
    969: "G6P = glucose 6-phosphate, not glucosamine 6-phosphate", 1758: "Pd = palladium; prephytoene-PP is PPPP",
    2023: "G1P = glucose 1-phosphate", 2095: "NA = sodium / nicotinic acid / noradrenaline",
    2907: "NA = sodium / nicotinic acid / noradrenaline", 2699: "Cr = chromium / creatine; this row is CAIR (the carboxylate)",
    2761: "MA is not methylisocitrate (2-MIC)", 2987: "AAD = aminoadipate; acetyl adenylate is AcAMP",
    7319: "AP is not acyl-DHAP", 8175: "15:0 = pentadecanoyl, not pentanoyl-CoA", 8915: "Nd = neodymium",
    9756: "Antra = omeprazole (brand)", 18857: "Delphin = delphinidin 3,5-diglucoside",
    20466: "AA = arachidonic / ascorbic acid", 40060: "HC = hydrocortisone", 40483: "Gd = gadolinium",
    40684: "NAG = N-acetylglucosamine", 104814: "NAG = N-acetylglucosamine",
    40758: "A5P = arabinose 5-phosphate", 40827: "D-Glu = D-glutamate, not D-glutamine (D-Gln)",
    40997: "Lac = lactate / lactose", 41007: "D-Tag = D-tagatose", 41105: "TCA = trichloroacetic acid / the TCA cycle",
    41345: "Li = lithium", 43030: "G6P = glucose 6-phosphate, not 6-phosphogluconate",
    44522: "M6P = mannose 6-phosphate", 44594: "Lyso-PA = lysophosphatidic acid, not lyso-PAF",
    96936: "PA = phosphatidic acid / phenylacetate", 104811: "EC = epicatechin",
    # curated rows outside the 260 (neither owned nor shared): the loophole's other half
    41456: "F6P = fructose 6-phosphate, not fructoselysine 6-phosphate",
    40622: "MAG = monoacylglycerol, not mycophenolic acid glucuronide (MPAG)",
    1210: "Xyl = xylose, not xylulose (Xul)",
    40703: "PQ = plastoquinone / paraquat", 43844: "dR1P = deoxyribose 1-phosphate, not ribulose 1-phosphate",
    2733: "DolPP = dolichyl diphosphate, not dolichyl phosphate",
    # not curated: the same abbreviations' other rows the current rule keeps in the single shape
    42670: "F6P = fructose 6-phosphate, not fructoselysine 6-phosphate",
    43029: "G6P = glucose 6-phosphate, not galactosamine 6-phosphate",
    6360: "2PG = 2-phosphoglycerate, not 2-phenylethanol glucuronide",
    18481: "Lac = lactate / lactose, not lucidenic acid C",
}
AMB_EXTRA = {7134: "2-OG: 2-oxoglutarate in a TCA text, 2-oleoylglycerol in a lipid one; PathBank lists it as this row's synonym"}
if __name__ == "__main__":
    rows = json.load(open(sys.argv[1], encoding="utf-8"))
    audit = {r["id"] for r in rows}
    assert not set(RIGHT) & set(WRONG)
    out = {}
    for i in sorted(audit | set(RIGHT) | set(WRONG) | set(AMB_EXTRA)):
        v = "right" if i in RIGHT else "wrong" if i in WRONG else "amb"
        out[str(i)] = {"verdict": v, "why": RIGHT.get(i) or WRONG.get(i) or AMB_EXTRA.get(i) or "PathBank label with no conventional meaning, or shared by several compounds",
                       "in_260": i in audit}
    json.dump(out, open(sys.argv[2], "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    c = {}
    for v in out.values():
        key = (v["in_260"], v["verdict"]); c[key] = c.get(key, 0) + 1
    print(sorted(c.items()))
