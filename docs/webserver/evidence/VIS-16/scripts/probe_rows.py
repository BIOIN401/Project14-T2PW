"""VIS-16 probe universe: every PathBank row whose short name is one of the probe abbreviations (VIS-13 evalmech ABBR,
reviewer abbr.py ABBR, and the VIS-16 glycolysis/TCA set). Prints the curated + not_synonym ones (need an eye verdict)
and the counts. usage: probe_rows.py"""
import json, re, collections
k = lambda s: re.sub(r"[\W_]+", "", str(s or "").casefold())
EVAL = ("ATP ADP AMP GTP GDP GMP CTP CDP CMP UTP UDP UMP dATP dTTP dCTP dGTP NAD NAD+ NADH NADP NADP+ NADPH FAD FADH2 FMN "
        "CoA AcCoA Pi PPi SAM SAH PEP DHAP G3P GAP G6P F6P FBP F16BP R5P Ru5P E4P S7P 2PG 3PG OAA aKG KG cAMP cGMP GSH GSSG "
        "THF DHF PLP TPP ThDP ACP CO2 H2O NH3 H2O2 IMP XMP PRPP IPP DMAPP GPP FPP GGPP MEP DXP UQ MK PQ Glc Gal Fru Man Rib "
        "Xyl Ara Fuc Rha GlcNAc GalNAc ManNAc Neu5Ac GlcA GalA Kdo Hep UDP-Glc UDP-GlcNAc Ala Arg Asn Asp Cys Gln Glu Gly His "
        "Ile Leu Lys Met Phe Pro Ser Thr Trp Tyr Val Orn Cit GABA DOPA 5-HT ALA PBG O2 H+ Na+ K+ Ca2+ HCO3- LPS PG PE PC PS "
        "PI DAG TAG CDP-DAG PA LPA Cer S1P SM").split()
REV = ("ATP ADP AMP GTP GDP GMP CTP CDP CMP UTP UDP UMP dATP dTTP dCTP dGTP NAD NAD+ NADH NADP NADP+ NADPH FAD FADH2 FMN CoA "
       "AcCoA Pi PPi SAM SAH PEP DHAP G3P GAP G6P F6P FBP F16BP R5P Ru5P E4P S7P 2PG 3PG 1,3-BPG OAA aKG KG cAMP cGMP GSH GSSG "
       "THF DHF PLP TPP ThDP ACP CO2 H2O NH3 H2O2 IMP XMP PRPP IPP DMAPP GPP FPP GGPP MEP DXP HMBPP CDP-ME UQ MK PQ Q10 Glc Gal "
       "Fru Man GlcNAc UDP-Glc UDP-GlcNAc Ala Gly Ser Thr Cys Met Glu Gln Asp Asn Lys Arg His Phe Tyr Trp Pro Leu Ile Val Orn "
       "Cit GABA DOPA L-DOPA 5-HT DA NE Epi ALA PBG Chl Mg Fe Zn Cu O2 H+ Na+ K+ Ca2+ Cl- HCO3- LPS PG PE PC PS PI DAG TAG MAG "
       "CDP-DAG PA LPA Cer S1P SM").split()
GLYTCA = ("G6P F6P F1,6BP F16BP FBP F-1,6-BP DHAP GAP G3P GA3P 1,3-BPG 13BPG BPG 3PG 2PG PEP Pyr Glu Gln Asp OAA aKG α-KG "
          "2-OG 2OG Suc Succ Fum Mal Cit Icit ICT SucCoA Succ-CoA AcCoA Ac-CoA NAD NAD+ NADH ATP ADP Lac Glc Pi CoA").split()
ABBR = list(dict.fromkeys(EVAL + REV + GLYTCA))
if __name__ == "__main__":
    rows = json.load(open("C:/t/vis13-work/r1/all_compounds.json", encoding="utf-8"))
    D = json.load(open("C:/t/vis16/data/pathbank_short_names.json", encoding="utf-8"))
    NS, OWN, SHR, CUR = (set(D[n]) for n in ("not_synonym", "owned", "shared", "curated"))
    want = {k(a) for a in ABBR}
    hits = collections.defaultdict(list)
    for r in rows:
        if k(r["short_name"]) in want:
            hits[k(r["short_name"])].append(r)
    n = collections.Counter()
    for key in sorted(hits):
        for r in hits[key]:
            i = int(r["id"]); cls = ("NS" if i in NS else "own-syn") + ("+cur" if i in CUR else "")
            n[cls] += 1
            if i in NS and i in CUR:
                tag = ("O" if i in OWN else "-") + ("S" if i in SHR else "-")
                print(f'{i}|{r["short_name"]}|{r["name"][:50]}|{tag}|rows_with_short={len(hits[key])}'.encode("ascii", "replace").decode())
    print(dict(n), "abbr", len(ABBR), "abbr with rows", len(hits))
