# Plant runs, 2026-12-23: 100 rows twice, and 100 new rows

Model gemma-4-31b-it, name and organism only, 40 searches allowed. Counts only: no step was checked for correctness.
Lists, runs and per-row records: `C:/t/plant100/` (`p1`, `p2`, `n1`; `record.csv` and `causes.csv` in each).

| Pass | Rows | Code |
|---|---|---|
| p1, baseline | the plant list, position numbers of 16 names restored from the CSV | `ceab9c33` (job 139 in) |
| n1, new coverage | next 100 rows of the CSV in its own order, Arabidopsis; 7 names of the held-out Y half left out unseen | `ceab9c33` |
| p2, rerun of p1 | same as p1 | `f673283e` (jobs 143, 144, 145 added) |

## New rows (n1) beside the baseline (p1)

| | p1 | n1 |
|---|---|---|
| Failed | 3 | 10 |
| Solid core steps | 630 | 461 |
| Dashed steps | 1477 | 475 |
| Thin rows, under 3 solid | 38 | 49 |
| Rows that ended with no paper | 24 | 62 |
| Loop ended by the model saying done | 82 | 75 |
| Searches left of 40, median | 33 | 33 |

Main reasons a proposed step was dashed in the search loop (steps, rows): the organism has no gene for the EC number: p1 196 in 34, n1 148 in 31 (Arabidopsis,
one EC number); no tool had returned the record cited: p1 154 in 16, n1 173 in 15; no EC number known: p1 70 in 21, n1 24 in 9.

Why the thin rows are thin was not settled: a safety filter stopped that check on 2026-12-23. It was not retried and is not to be.

## Baseline (first) and rerun (second)

The difference is within noise. Most model replies came from the cache (the rerun cost about a cent), so this tests the code and not the spread between fresh runs.

| Total | First | Second | Change |
|---|---|---|---|
| solid core steps | 630 | 627 | -3 |
| dashed steps | 1477 | 1474 | -3 |
| solid neighbour steps | 23 | 23 | +0 |
| thin rows (under 3 solid) | 38 | 38 | +0 |
| rows with no solid step | 20 | 19 | -1 |
| failed rows | 3 | 3 | +0 |
| rows with no paper | 24 | 24 | +0 |
| searches made | 730 | 732 | +2 |
| searches left, median | 33.0 | 33.0 | +0 |
| loop end: model said done | 82 | 82 | +0 |
| loop end: dry searches | 15 | 15 | +0 |
| loop end: bad replies | 3 | 3 | +0 |

Solid core steps: change -3, 95% range -12 to +3 (rows resampled), sign-flip p = 1.00. 1 rows up, 1 down, 98 the same. Steps that appear 2, steps that disappear 5.

| Row | Name | Status | Papers | Solid | Dashed | Searches | Loop end | Solid steps new / gone |
|---|---|---|---|---|---|---|---|---|
| g_1 | Hexadecanoic acid biosynthesis | abstract_only | 1 | 31 | 6 | 7 | model said done | 0 / 0 |
| g_2 | Ascorbate biosynthesis | abstract_only | 3 | 15 -> 11 | 54 -> 51 | 8 -> 10 | model said done | 1 / 5 |
| g_3 | Sucrose biosynthesis | ok | 3 | 12 | 73 | 5 | model said done | 0 / 0 |
| g_4 | Octadecanoic acid biosynthesis | abstract_only | 2 | 30 | 8 | 6 | dry searches | 0 / 0 |
| g_5 | Arginine biosynthesis | abstract_only | 3 | 29 | 49 | 9 | model said done | 0 / 0 |
| g_6 | Proline biosynthesis | abstract_only | 2 | 5 | 69 | 5 | model said done | 0 / 0 |
| g_7 | Benzaldehyde biosynthesis | ok | 3 | 4 | 26 | 4 | model said done | 0 / 0 |
| g_8 | Ethanol fermentation | ok | 1 | 3 | 5 | 7 | dry searches | 0 / 0 |
| g_9 | Serine biosynthesis | abstract_only | 4 | 9 | 67 | 6 | dry searches | 0 / 0 |
| g_10 | Threonine biosynthesis | abstract_only | 1 | 4 | 68 | 5 | model said done | 0 / 0 |
| g_11 | Tetradecanoic acid biosynthesis | ok | 1 | 30 | 11 | 8 | model said done | 0 / 0 |
| g_12 | Histidine biosynthesis | abstract_only | 3 | 11 | 35 | 3 | model said done | 0 / 0 |
| g_13 | Palmitoleic acid biosynthesis | abstract_only | 3 | 0 | 2 | 6 | model said done | 0 / 0 |
| g_14 | Dodecanoic acid biosynthesis | ok | 1 | 30 | 4 | 5 | model said done | 0 / 0 |
| g_15 | Acetaldehyde biosynthesis | abstract_only | 3 | 8 | 18 | 5 | model said done | 0 / 0 |
| g_16 | 4-Aminobutyric acid biosynthesis | abstract_only | 3 | 16 | 28 | 7 | model said done | 0 / 0 |
| g_17 | Decanoic acid biosynthesis | abstract_only | 2 | 30 | 24 | 7 | model said done | 0 / 0 |
| g_18 | Butanoic acid biosynthesis | ok | 3 | 0 | 12 | 7 | model said done | 0 / 0 |
| g_19 | 3-Methylbutanal biosynthesis | ok | 0 | 0 | 3 | 7 | model said done | 0 / 0 |
| g_20 | Tryptophan biosynthesis | ok | 2 | 14 | 51 | 1 | model said done | 0 / 0 |
| g_21 | Asparagine biosynthesis | abstract_only | 1 | 3 | 10 | 6 | model said done | 0 / 0 |
| g_22 | Lysine biosynthesis | abstract_only | 2 | 9 | 32 | 6 | model said done | 0 / 0 |
| g_23 | Glycerol biosynthesis | abstract_only | 3 | 7 | 4 | 4 | model said done | 0 / 0 |
| g_24 | Glucitol biosynthesis | ok | 1 | 4 | 13 | 9 | model said done | 0 / 0 |
| g_25 | Melatonin biosynthesis | abstract_only | 4 | 5 | 6 | 5 | model said done | 0 / 0 |
| g_26 | 1H-Indole-3-acetic acid biosynthesis | abstract_only | 1 | 1 | 2 | 10 | model said done | 0 / 0 |
| g_27 | Propanoic acid biosynthesis | ok | 1 | 4 | 10 | 10 | model said done | 0 / 0 |
| g_28 | Isopentyl alcohol biosynthesis | ok | 1 | 1 | 18 | 11 | model said done | 0 / 0 |
| g_29 | Benzyl alcohol biosynthesis | abstract_only | 3 | 4 | 26 | 13 | bad replies | 0 / 0 |
| g_30 | 2-Methyl-1-propanol biosynthesis | ok | 1 | 1 | 15 | 7 | model said done | 0 / 0 |
| g_31 | Oxalic acid biosynthesis | ok | 1 | 3 | 8 | 5 | model said done | 0 / 0 |
| g_32 | Phenylacetaldehyde biosynthesis | abstract_only | 1 | 1 | 1 | 3 | model said done | 0 / 0 |
| g_33 | 2-Methyl-1-butanol biosynthesis | ok | 0 | 1 | 2 | 8 | model said done | 0 / 0 |
| g_34 | 2-Methylpropanal biosynthesis | ok | 0 | 0 | 1 | 8 | model said done | 0 / 0 |
| g_35 | 2-(4-Hydroxyphenyl)ethanol biosynthesis | ok | 1 | 0 | 6 | 15 | model said done | 0 / 0 |
| g_36 | Pantothenate biosynthesis | abstract_only | 3 | 5 | 30 | 3 | model said done | 0 / 0 |
| g_37 | Butanal biosynthesis | ok | 0 | 0 | 1 | 7 | model said done | 0 / 0 |
| g_38 | 2-Phenylethanol biosynthesis | abstract_only | 1 | 5 | 4 | 8 | model said done | 0 / 0 |
| g_39 | Nicotinic acid biosynthesis | abstract_only | 3 | 8 | 17 | 5 | model said done | 0 / 0 |
| g_40 | Pyridoxine biosynthesis | abstract_only | 2 | 7 | 5 | 10 | model said done | 0 / 0 |
| g_41 | Butyl acetate biosynthesis | abstract_only | 2 | 0 | 6 | 6 | model said done | 0 / 0 |
| g_42 | Indole biosynthesis | abstract_only | 3 | 1 | 35 | 10 | model said done | 0 / 0 |
| g_43 | Glutathione biosynthesis | abstract_only | 3 | 13 | 60 | 6 | model said done | 0 / 0 |
| g_44 | 2-Phenylethylamine biosynthesis | abstract_only | 1 | 5 | 1 | 6 | model said done | 0 / 0 |
| g_45 | Lactose biosynthesis | ok | 0 | 0 | 1 | 6 | model said done | 0 / 0 |
| g_46 | Histamine biosynthesis | ok | 0 | 10 | 1 | 6 | dry searches | 0 / 0 |
| g_47 | Adenosine biosynthesis | ok | 2 | 12 | 13 | 6 | model said done | 0 / 0 |
| g_48 | Propanal biosynthesis | abstract_only | 1 | 0 | 1 | 9 | dry searches | 0 / 0 |
| g_49 | 2,3-Butanedione biosynthesis | ok | 0 | 0 | 5 | 12 | model said done | 0 / 0 |
| g_50 | 5-Aminolevulinic acid biosynthesis | abstract_only | 4 | 11 | 4 | 7 | model said done | 0 / 0 |
| g_51 | Cadaverine biosynthesis | abstract_only | 4 | 9 | 22 | 8 | model said done | 0 / 0 |
| g_52 | xi-1-(3,4-Dihydroxyphenyl)-1,2-ethanediol biosynthesis | failed | 0 | 0 | 0 | 10 | model said done | 0 / 0 |
| g_53 | DOPA biosynthesis | abstract_only | 3 | 0 | 23 | 6 | model said done | 0 / 0 |
| g_54 | Stachyose biosynthesis | abstract_only | 3 | 5 | 6 | 5 | model said done | 0 / 0 |
| g_55 | Linamarin biosynthesis | ok | 0 | 0 | 2 | 5 | model said done | 0 / 0 |
| g_56 | Phytol biosynthesis | ok | 0 | 2 | 2 | 6 | model said done | 0 / 0 |
| g_57 | Phenylacetic acid biosynthesis | abstract_only | 3 | 4 | 16 | 11 | bad replies | 0 / 0 |
| g_58 | Spermine biosynthesis | abstract_only | 4 | 11 | 13 | 6 | dry searches | 0 / 0 |
| g_59 | (Z)-3-Hexenal biosynthesis | failed | 0 | 0 | 0 | 13 | dry searches | 0 / 0 |
| g_60 | Hydroxyacetic acid biosynthesis | abstract_only | 4 | 6 | 17 | 8 | model said done | 0 / 0 |
| g_61 | Galactinol biosynthesis | ok | 0 | 1 | 0 | 3 | model said done | 0 / 0 |
| g_62 | Pyridoxamine 5'-phosphate biosynthesis | abstract_only | 3 | 5 | 4 | 7 | dry searches | 0 / 0 |
| g_63 | Raffinose biosynthesis | ok | 0 | 3 | 0 | 12 | model said done | 0 / 0 |
| g_64 | Creatine biosynthesis | failed | 0 | 0 | 0 | 6 | model said done | 0 / 0 |
| g_65 | 3,4-Dihydroxyphenylacetic acid biosynthesis | ok | 1 | 3 | 0 | 10 | dry searches | 0 / 0 |
| g_66 | Agmatine biosynthesis | abstract_only | 3 | 2 | 7 | 5 | model said done | 0 / 0 |
| g_67 | Tryptamine biosynthesis | ok | 3 | 10 | 22 | 8 | model said done | 0 / 0 |
| g_68 | Hypoxanthine biosynthesis | ok | 0 | 11 | 3 | 4 | model said done | 0 / 0 |
| g_69 | Lactic acid biosynthesis | abstract_only | 3 | 2 | 10 | 9 | model said done | 0 / 0 |
| g_70 | Glutamine biosynthesis | ok | 2 | 10 | 3 | 6 | model said done | 0 / 0 |
| g_71 | Methanethiol biosynthesis | abstract_only | 2 | 1 | 12 | 7 | model said done | 0 / 0 |
| g_72 | Xanthine biosynthesis | ok | 0 | 1 | 1 | 7 | model said done | 0 / 0 |
| g_73 | Methylenebutanedioic acid biosynthesis | ok | 0 | 1 | 1 | 5 | model said done | 0 / 0 |
| g_74 | Bilirubin biosynthesis | ok | 2 | 1 | 11 | 3 | model said done | 0 / 0 |
| g_75 | Spermidine biosynthesis | ok | 1 | 5 | 1 | 5 | model said done | 0 / 0 |
| g_76 | Urea biosynthesis | abstract_only | 3 | 17 | 13 | 11 | model said done | 0 / 0 |
| g_77 | Allantoin biosynthesis | ok | 3 | 5 | 20 | 9 | model said done | 0 / 0 |
| g_78 | Melibiose biosynthesis | ok | 0 | 6 | 0 | 14 | model said done | 0 / 0 |
| g_79 | Lotaustralin biosynthesis | ok | 0 | 0 | 6 | 5 | model said done | 0 / 0 |
| g_80 | Riboflavine biosynthesis | abstract_only | 4 | 12 | 6 | 8 | model said done | 0 / 0 |
| g_81 | Inosine biosynthesis | ok | 3 | 18 | 28 | 9 | model said done | 0 / 0 |
| g_82 | Retinal biosynthesis | abstract_only | 3 | 2 | 19 | 12 | model said done | 0 / 0 |
| g_83 | 3-hydroxypropionate biosynthesis | ok | 0 | 0 | 1 | 13 | dry searches | 0 / 0 |
| g_84 | Myo-Inositol biosynthesis | abstract_only | 3 | 4 | 14 | 6 | dry searches | 0 / 0 |
| g_85 | Nicotinamide biosynthesis | abstract_only | 3 | 3 | 59 | 8 | dry searches | 0 / 0 |
| g_86 | Guanosine biosynthesis | abstract_only | 3 | 4 | 11 | 11 | model said done | 0 / 0 |
| g_87 | Uridine biosynthesis | abstract_only | 4 | 3 | 15 | 5 | bad replies | 0 / 0 |
| g_88 | Uric acid biosynthesis | abstract_only | 3 | 6 | 24 | 9 | model said done | 0 / 0 |
| g_89 | Xanthosine biosynthesis | ok | 3 | 12 | 15 | 8 | model said done | 0 / 0 |
| g_90 | Galactose biosynthesis | abstract_only | 3 | 2 | 57 | 11 | model said done | 0 / 0 |
| g_91 | Pyridoxamine biosynthesis | abstract_only | 3 | 0 | 2 | 6 | dry searches | 0 / 0 |
| g_92 | FAD biosynthesis | abstract_only | 2 | 12 | 7 | 9 | model said done | 0 / 0 |
| g_93 | gamma-Glutamyl-cysteine biosynthesis | ok | 0 | 2 | 1 | 3 | model said done | 0 / 0 |
| g_94 | Selenomethionine biosynthesis | ok | 0 | 8 | 6 | 8 | model said done | 0 / 0 |
| g_95 | Allantoic acid biosynthesis | abstract_only | 3 | 3 | 16 | 7 | dry searches | 0 / 0 |
| g_96 | Citrulline biosynthesis | abstract_only | 3 | 12 | 16 | 6 | dry searches | 0 / 0 |
| g_97 | 5-Oxo-2-pyrrolidinecarboxylic acid biosynthesis | ok | 0 | 0 | 1 | 10 | model said done | 0 / 0 |
| g_98 | Homocysteine biosynthesis | ok | 1 | 3 | 5 | 5 | model said done | 0 / 0 |
| g_99 | 2-Oxopropanal biosynthesis | abstract_only | 2 | 0 -> 1 | 7 | 9 | model said done | 1 / 0 |
| g_100 | Prostaglandin E2 biosynthesis | ok | 0 | 1 | 1 | 8 | model said done | 0 / 0 |
