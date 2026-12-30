"""Job 276: the glance knows the title's molecule by the synonyms the file holds and by a form with a leading stereo mark."""
from t2pw_slim.llm.second_look import gaps
from t2pw_slim.out.describe_terms import _Text
from t2pw_slim.out.overview import named
from t2pw_slim.model import Compound, Participant, Pathway, Reaction
from t2pw_slim.out.describe import describe
from t2pw_slim.out.title import title_matches


def _pw(title, mols, steps):
    """mols: {name: synonyms}; steps: (input, output)."""
    return Pathway(name=title, organism="Homo sapiens",
                   compounds=[Compound(id=n, name=n, synonyms=s, formula="C2") for n, s in mols.items()],
                   reactions=[Reaction(id=f"r{k}", inputs=[Participant(ref=a)], outputs=[Participant(ref=b)])
                              for k, (a, b) in enumerate(steps, 1)])


def _glance(pw):
    return describe(pw).split("\n")[2]


def test_a_synonym_and_a_stereo_form_are_named():
    pw = _pw("Zed biosynthesis", {"Aye": [], "ZD": ["<i>zed</i>"]}, [("Aye", "ZD")])
    assert "a confirmed step makes ZD, named in its title." in _glance(pw)
    pw = _pw("Zed biosynthesis", {"Aye": [], "(2R,3S)-Zed": []}, [("Aye", "(2R,3S)-Zed")])
    assert "a confirmed step makes (2R,3S)-Zed, named in its title." in _glance(pw)
    pw = _pw("Zed biosynthesis", {"Aye": [], "Zed": [], "S-Zed": []}, [("Zed", "Aye"), ("Aye", "S-Zed")])
    pw.reactions[0].reversible = False
    assert "no confirmed step makes Zed by that name; one makes S-Zed." in _glance(pw)


def test_exact_name_wins_two_say_nothing_and_no_part_of_a_word():
    pw = _pw("Zed biosynthesis", {"ZD": ["Zed"], "R-S-Zed": [], "Zedol": ["Zed phosphate"]}, [])
    assert title_matches(pw) == (["ZD"], ["ZD"])
    two = _pw("Zed biosynthesis", {"Aye": [], "R-Zed": [], "S-Zed": []}, [("Aye", "R-Zed")])
    assert _glance(two).endswith("joined.")  # two are not told apart: none is named, and neither is called missing
    assert title_matches(two) == ([], ["R-Zed", "S-Zed"])
    assert title_matches(_pw("Zed biosynthesis", {"Zed": [], "Q": ["zed"]}, []))[0] == ["Zed"]


def test_two_products_and_one_that_is_not_made():
    pw = _pw("Zed and Wye biosynthesis", {"Aye": [], "Zed": [], "W": ["Wye"]}, [("Aye", "Zed"), ("Zed", "W")])
    assert "confirmed steps make Zed and W, named in its title." in _glance(pw)
    pw = _pw("Zed biosynthesis", {"Aye": [], "ZD": ["Zed"]}, [("ZD", "Aye")])
    assert "no confirmed step makes ZD." in _glance(pw)  # nothing makes it


def test_the_route_is_told_as_before():
    chain = [f"the very long name of molecule number {i} in the line" for i in range(30)]
    steps = list(zip(chain, chain[1:]))
    mols = {n: [] for n in chain}
    mols = {**mols, chain[-1]: ["Zed"]}
    old = describe(_pw("Zed pathway", mols, steps))  # no clause: not a synthesis title
    new = describe(_pw("Zed biosynthesis", mols, steps))
    assert old.split("## Follow it")[1] == new.split("## Follow it")[1] and "named in its title." in new


def test_the_gap_rules_read_the_same_molecules_as_the_page():
    pw = _pw("Zed biosynthesis", {"Aye": [], "ZD": ["Zed"]}, [("Aye", "ZD")])
    assert gaps(pw)[1] == []  # job 283: found by its synonym, so the product is no loose end


def test_a_class_entry_is_never_said_not_made():
    for formula, said in ((None, False), ("C3H5O2R", False), ("C3H6O2Rb", True)):
        pw = _pw("Zed biosynthesis", {"Aye": [], "Q": [], "Zeds": ["Zed"]}, [("Aye", "Q")])
        pw.compounds[2].formula = formula
        assert ("no confirmed step makes Zeds" in _glance(pw)) is said
        assert bool(named(_Text(pw), pw.reactions, [], set())[1]) is said


def test_the_mirror_form_is_not_named_as_one_of_two_products():
    pw = _pw("D-Zed and Wye biosynthesis", {"L-Zed": [], "W": ["Wye"]}, [("L-Zed", "W")])
    assert title_matches(pw)[0] == ["W"]
