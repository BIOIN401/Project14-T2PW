"""Job 242's rule on literal inputs: CO2 and hydrogencarbonate are one molecule to the ruler, and the main molecules must still match.
    python check_forms.py   (PYTHONPATH=<tree>/slim)"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[5] / "slim" / "tests" / "set"))
import score


def pw(inputs, outputs):
    names = inputs + outputs
    return {"compounds": [{"id": n, "name": n} for n in names],
            "reactions": [{"id": "r1", "status": "filled", "inputs": [{"ref": n} for n in inputs], "outputs": [{"ref": n} for n in outputs]}]}


def gold(inputs, outputs):
    return {"steps": [{"inputs": inputs, "outputs": outputs}]}


assert {score.norm(n) for n in ("CO2", "HCO3-", "Hydrogen carbonate", "bicarbonate", "Carbonic acid", "Carbon dioxide")} == {"carbondioxide"}
assert score.norm("Carbamate") != "carbondioxide" and score.norm("Carbon monoxide") != "carbondioxide"
# the same step written with the other form, the other way round
assert score.classify(pw(["ATP", "Ammonia", "HCO3-"], ["ADP", "carbamoyl phosphate"]),
                      gold(["carbamoyl phosphate", "ADP"], ["Ammonium", "ATP", "Carbon dioxide"])) == ["other direction"]
assert score.classify(pw(["acetyl-CoA", "HCO3-"], ["malonyl-CoA"]), gold(["acetyl-CoA", "Carbon dioxide"], ["malonyl-CoA"])) == ["found"]
# the carbon source alone is no match: the main molecules differ
assert score.classify(pw(["pyruvate", "HCO3-"], ["oxaloacetate"]), gold(["acetyl-CoA", "Hydrogen carbonate"], ["malonyl-CoA"])) == ["missing"]
print("ok")
