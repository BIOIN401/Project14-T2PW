"""Job 272: the glance and route stand above the pictures on pathway.html, the rest under the map; no words change."""
from t2pw_slim.model import Compound, Participant, Pathway, Reaction
from t2pw_slim.out.describe import describe, to_html, write_description

CHAIN = '<div class="scroll"><img src="overview.svg" alt="confirmed steps"></div>'
MAP = '<div class="scroll"><svg>map</svg></div>'


def _pw(steps):
    names = sorted({n for pair in steps for n in pair})
    return Pathway(name="Test", organism="Homo sapiens", compounds=[Compound(id=n, name=n) for n in names],
                   reactions=[Reaction(id=f"r{k}", inputs=[Participant(ref=a)], outputs=[Participant(ref=b)])
                              for k, (a, b) in enumerate(steps, 1)])


def _page(tmp_path, pw, pictures):
    (tmp_path / "pathway.html").write_text(f"<body><h1>T</h1>{pictures}</body></html>", encoding="utf-8")
    write_description(pw, tmp_path)
    return (tmp_path / "pathway.html").read_text(encoding="utf-8")


def _words(s):
    return sorted(line for line in s.splitlines() if line.startswith(("<h", "<p>", "<li>")) and "see below" not in line)


def test_route_above_the_chain_picture_rest_under_the_map(tmp_path):
    pw = _pw([("Aye", "Bee"), ("Bee", "Cee"), ("Zed", "Bee")])
    s = _page(tmp_path, pw, CHAIN + MAP)
    at = [s.index(x) for x in ("Follow it", "Branches and where it stops: see below the full map.", CHAIN, MAP, "Branches and separate", "<h2>Where it stops")]
    assert at == sorted(at) and s.endswith("</section>\n</body></html>")
    assert _words(s) == _words(to_html(describe(pw)))
    assert (tmp_path / "description.md").read_text(encoding="utf-8") == describe(pw)


def test_no_chain_picture_no_branch_no_step_no_page(tmp_path):
    s = _page(tmp_path, _pw([("Aye", "Bee")]), MAP)
    assert s.index("Follow it") < s.index("Where it stops: see below the full map.") < s.index(MAP) < s.index("<h2>Where it stops")
    s = _page(tmp_path, _pw([("Aye", "Bee")]), '<div class="scroll">no drawing</div>')
    assert "Where it stops: see below.</p>" in s
    s = _page(tmp_path, _pw([]), MAP)
    assert s.index("We built no step") < s.index(MAP) < s.index("<h2>Where it stops")
    (tmp_path / "pathway.html").unlink()
    write_description(_pw([]), tmp_path)
    assert not (tmp_path / "pathway.html").exists()
