"""Job 284: the first line and summary.json say yes, no or cannot tell for the title molecule, with the names the gap search kept."""
from t2pw_slim.model import Compound, Participant, Pathway, Reaction
from t2pw_slim.out.describe import describe
from t2pw_slim.out.report import summary


def _say(formula="C2", names=("zedate",), ends=("Aye", "zedate"), title="Zedic acid biosynthesis"):
    pw = Pathway(name=title, organism="Homo sapiens", run={"title_names": list(names)} if names else {},
                 compounds=[Compound(id="Aye", name="Aye", formula="C2"), Compound(id="Q", name="Q", formula="C2"),
                            Compound(id="zedate", name="zedate", formula=formula)],
                 reactions=[Reaction(id="r1", inputs=[Participant(ref=ends[0])], outputs=[Participant(ref=ends[1])])])
    return summary(pw, "ok", "", "", {})["title_molecule"], describe(pw).split("\n")[2]


def test_the_title_molecule_is_yes_no_or_cannot_tell():
    said, line = _say()
    assert said == "yes" and "no confirmed step" not in line and "cannot be told" not in line
    said, line = _say(ends=("Aye", "Q"))
    assert said == "no" and "no confirmed step makes zedate." in line
    said, line = _say(formula=None, ends=("Aye", "Q"))  # a missing formula is never "no"
    assert said == "cannot tell" and "cannot be told whether a confirmed step makes zedate" in line
    said, line = _say(names=())  # an old file without the key: no match
    assert said == "cannot tell" and "no molecule in the file has its name" in line
    assert _say(title="Zedic acid metabolism")[0] == "cannot tell"
