"""OQ-70 round 2: does libsbml accept SBO:0000284 as a species' own sboTerm, and SBO:0000019 on a modifier, with no warning? (libsbml 5.21.1)"""
import libsbml

IGN = (99508, 20513, 20616, 80501, 80601)
for label, sp_term, mod_term in (("species 284, modifier 19", 284, 19), ("species 252 (protein), modifier 19", 252, 19), ("species 284, modifier 13", 284, 13),
                                 ("species 252, modifier 284", 252, 284)):
    doc = libsbml.SBMLDocument(3, 2)
    m = doc.createModel(); m.setId("m")
    c = m.createCompartment(); c.setId("c"); c.setConstant(True); c.setSpatialDimensions(3.0)
    for sid in ("a", "b", "e"):
        s = m.createSpecies(); s.setId(sid); s.setCompartment("c"); s.setHasOnlySubstanceUnits(False); s.setBoundaryCondition(False); s.setConstant(False)
        if sid == "e":
            s.setSBOTerm(sp_term)
    r = m.createReaction(); r.setId("r"); r.setReversible(False); r.setSBOTerm(655)
    x = r.createReactant(); x.setSpecies("a"); x.setConstant(True)
    y = r.createProduct(); y.setSpecies("b"); y.setConstant(True)
    m1 = r.createModifier(); m1.setSpecies("e"); m1.setSBOTerm(mod_term)
    doc.checkConsistency()
    errs = [(doc.getError(i).getErrorId(), doc.getError(i).getSeverityAsString(), doc.getError(i).getMessage()[:90].replace("\n", " ")) for i in range(doc.getNumErrors())]
    print(label, "->", sorted(set(e for e in errs if e[0] not in IGN)))
