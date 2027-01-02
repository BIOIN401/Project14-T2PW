from t2pw_slim.lookup.kegg_parse import parse_module


def route(*lines):
    return parse_module("ENTRY       M0 Module\nREACTION    " + "\n            ".join(lines) + "\nCOMPOUND    C1 x\n///\n")[0]


def test_single_alternative_beside_a_plus_group():
    assert route("R02289+R08433,R10243  C00237 + C00440 -> C00101 + C00024") == [(["R10243"], ["C00237", "C00440"], ["C00101", "C00024"])]
    assert route("R00472,R00473+R10612  C00024 + C00048 -> C00149") == [(["R00472"], ["C00024", "C00048"], ["C00149"])]


def test_plain_and_plus_only_lines():
    assert route("R00001,R00002  C00001 -> C00002") == [(["R00001", "R00002"], ["C00001"], ["C00002"])]
    assert route("R00001+R00002  C00001 -> C00002", "R00003  C00002 -> C00003") == [(["R00003"], ["C00002"], ["C00003"])]
