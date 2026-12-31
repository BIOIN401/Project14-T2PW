from t2pw_slim.llm.schema import EXTRACT_SCHEMA, step_from

STEP_KEYS = {"kind", "inputs", "outputs", "enzymes", "place", "from_place", "to_place", "cargo", "reversible",
             "certainty", "scope", "quote"}


def _objects(node):
    if isinstance(node, dict):
        if node.get("type") == "object":
            yield node
        for v in node.values():
            yield from _objects(v)
    elif isinstance(node, list):
        for v in node:
            yield from _objects(v)


def test_every_object_is_closed_and_fully_required():
    assert EXTRACT_SCHEMA["strict"] is True
    for o in _objects(EXTRACT_SCHEMA["schema"]):
        assert o["additionalProperties"] is False
        assert set(o["required"]) == set(o["properties"])


def test_reaction_branch_needs_a_name_each_side_and_matches_what_step_from_reads():
    reaction, transport = EXTRACT_SCHEMA["schema"]["properties"]["steps"]["items"]["anyOf"]
    assert set(reaction["properties"]) == STEP_KEYS == set(transport["properties"])
    assert reaction["properties"]["inputs"]["minItems"] == reaction["properties"]["outputs"]["minItems"] == 1
    assert transport["properties"]["inputs"]["minItems"] == 0
    # the same empty side that the schema refuses is the one step_from drops
    empty = {"kind": "reaction", "inputs": [], "outputs": [{"name": "b"}], "quote": "q"}
    assert step_from(empty)[0] is None
    assert step_from({**empty, "inputs": [{"name": "a", "coef": None}]})[0] is not None
