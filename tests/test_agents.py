from src import agents


def test_choose_next_follows_valid_request():
    assert agents.choose_next("researcher", [], []) == "researcher"
    assert agents.choose_next("analyst", ["researcher"], ["fact"]) == "analyst"
    assert agents.choose_next("writer", [], []) == "writer"


def test_choose_next_guards():
    assert agents.choose_next("analyst", [], []) == "researcher"            # no facts yet
    assert agents.choose_next("analyst", ["researcher"], []) == "writer"    # researcher found nothing
    assert agents.choose_next("researcher", ["researcher"], ["f"]) == "writer"  # no repeats, loop must end
    assert agents.choose_next("banana", [], []) == "researcher"
    assert agents.choose_next(None, ["researcher", "analyst"], ["f"]) == "writer"


def test_clean_facts_handles_messy_output():
    raw = [{"text": "A leads B", "source": "x.txt"}, "plain fact", {"text": ""}]
    assert agents.clean_facts(raw) == ["A leads B (source: x.txt)", "plain fact"]
    assert agents.clean_facts([{"text": "A", "source": "s"}, "b", {"text": " "}]) == ["A (source: s)", "b"]
    assert agents.clean_facts("not a list") == []
    assert agents.clean_facts(None) == []
