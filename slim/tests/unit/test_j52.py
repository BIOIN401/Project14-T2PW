from t2pw_slim.llm.agent_ground import no_main_side


def test_no_main_side():
    assert no_main_side(["water"], ["Acyl-carrier protein", "Dodecanoic acid"]) == "input"
    assert no_main_side([], ["x"]) == "input"
    assert no_main_side(["AMP"], ["IMP"]) == ""
    assert no_main_side(["ATP", "CO2", "H2O", "NH3"], ["Carbamoyl phosphate", "ADP"]) == ""
    assert no_main_side(["ATP", "NADH"], ["ADP", "NAD+"]) == "input"
