from pathlib import Path
P = Path("C:/t/vis18/tests/test_vis18_accurate_fallback.py")
s = P.read_text(encoding="utf-8")
old = '''    ("calycosin", 19661, "Calycosin 7-galactoside", {"hmdb": "HMDB0038821"}, {"kegg": "C01562", "chebi": "17793"}),
]'''
new = '''    ("calycosin", 19661, "Calycosin 7-galactoside", {"hmdb": "HMDB0038821"}, {"kegg": "C01562", "chebi": "17793"}),
    ("alanine", 40, "β-Alanine", {"kegg": "C00099", "hmdb": "HMDB0000056"}, {}),  # corpus 13 (SBML only): a synonym tie
    ("hexadecenal", 16618, "Phytal", {"hmdb": "HMDB0035654"}, {"kegg": "C06123", "chebi": "17585"}),  # corpus 115
]'''
assert s.count(old) == 1; s = s.replace(old, new)
old = '''    ("UDP", 201, "Uridine 5'-diphosphate", {"kegg": "C00015", "hmdb": "HMDB0000295"}, {}),  # reviewed
]'''
new = '''    ("UDP", 201, "Uridine 5'-diphosphate", {"kegg": "C00015", "hmdb": "HMDB0000295"}, {}),  # reviewed
    ("CoA", 1099, "Coenzyme A", {"kegg": "C00010", "hmdb": "HMDB0001423"}, {}),  # reviewed (corpus 75, SBML only)
    ("p-coumaroyl-CoA", 41476, "4-Coumaroyl-CoA", {"chebi": "CHEBI:15499"}, {}),  # para = 4- (corpus 112, SBML only)
    ("3,4-dihydroxy-2-butanone-4-phosphate (DHBP)", 41129, "3,4-Dihydroxy-2-butanone-4-P", {"chebi": "CHEBI:50606"}, {}),  # -P
]'''
assert s.count(old) == 1; s = s.replace(old, new)
P.write_text(s, encoding="utf-8")
print("ok")
