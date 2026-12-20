"""Job 33: kegg_promote on the heme run's own case. The KEGG replies are KEGG's own text for R03197 (fetched 2026-12-19), recorded here."""
from sample import FakeFetcher

from t2pw_slim.lookup.kegg_promote import promote
from t2pw_slim.model import Compound, Evidence, Participant, Pathway, Reaction

R03197 = ("ENTRY       R03197                      Reaction\nNAME        uroporphyrinogen-III carboxy-lyase\n"
          "EQUATION    C01051 <=> C03263 + 4 C00011\nRCLASS      RC00872  C01051_C03263\nENZYME      4.1.1.37\n"
          "ORTHOLOGY   K01599  uroporphyrinogen decarboxylase [EC:4.1.1.37]\n///\n")
KEGG = {"find/genome/Homo+sapiens": "T01001\thsa; Homo sapiens (human)\n", "get/rn:R03197": R03197,
        "link/hsa/ec:4.1.1.37": "ec:4.1.1.37\thsa:7389\n", "link/ko/rn:R03197": "rn:R03197\tko:K01599\n",
        "link/hsa/ko:K01599": "ko:K01599\thsa:7389\n"}
MAP = Evidence(kind="db", db="KEGG", accession="R03197", note="KEGG map map00860 (Porphyrin metabolism), reaction R03197, EC 4.1.1.37")


def heme(extra_note=""):
    pw = Pathway(name="Heme biosynthesis", organism="Homo sapiens")
    pw.compounds += [Compound(id="c1", name="hydroxymethylbilane", kegg="C01024"), Compound(id="c2", name="Uroporphyrinogen III", kegg="C01051"),
                     Compound(id="c3", name="Coproporphyrinogen III", kegg="C03263"), Compound(id="c4", name="protoporphyrinogen IX", kegg="C01079"),
                     Compound(id="c5", name="CO2", kegg="C00011", side=True)]
    P = lambda *r: [Participant(x) for x in r]  # noqa: E731
    pw.reactions += [Reaction(id="r1", inputs=P("c1"), outputs=P("c2"), status="stated"),  # the paper's steps on both sides of the gap
                     Reaction(id="r2", inputs=P("c3"), outputs=P("c4"), status="stated"),
                     Reaction(id="r3", inputs=P("c2"), outputs=P("c3", "c5"), status="possible",
                              evidence=[Evidence(kind="db", db="KEGG", accession="R03197", note=MAP.note + extra_note)])]
    return pw


def test_a_gene_backed_map_step_between_two_stated_steps_becomes_filled():
    pw = heme()
    out = promote(pw, FakeFetcher(KEGG))
    assert pw.by_id()["r3"].status == "filled" and out["promoted"][0]["genes"] == ["7389"] and "r3" in pw.run["weak_direction"]


def test_a_step_made_possible_on_purpose_or_without_a_gene_stays():
    pw = heme(extra_note="; hsa has no gene for it, so it is only possible")
    assert promote(pw, FakeFetcher(KEGG))["promoted"] == [] and pw.by_id()["r3"].status == "possible"
    pw = heme()
    out = promote(pw, FakeFetcher({**KEGG, "link/hsa/ko:K01599": "", "link/hsa/ec:4.1.1.37": ""}))  # the organism has no gene: the gate stays
    assert out["promoted"] == [] and out["no_gene"] == ["r3"]
