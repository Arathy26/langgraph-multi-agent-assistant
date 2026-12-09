import pytest
from fakes import FakeLLM, fake_index, j

from src import graph as graph_module
from src.agents import NO_ANSWER


def run(script, question="Who leads Fleet Hub?"):
    llm = FakeLLM(script)
    result = graph_module.run_question(graph_module.build_graph(llm, fake_index()), question)
    return result, llm


FACT = j(facts=[{"text": "Priya Nair leads the Cloud Platform team, which runs Fleet Hub.", "source": "02_teams.txt"}])


def test_simple_question_goes_researcher_writer_reviewer():
    result, llm = run({
        "supervisor": [j(next="researcher", reason="need facts"), j(next="writer", reason="enough")],
        "researcher": [FACT],
        "writer": ["Priya Nair.\nSources: 02_teams.txt"],
        "reviewer": [j(supported=True, problem="")],
    })
    assert result["answer"].startswith("Priya Nair")
    assert result["agents_run"] == ["researcher"]
    assert result["verified"] is True
    assert [s["agent"] for s in result["trace"]] == ["supervisor", "researcher", "supervisor", "writer", "reviewer"]
    assert llm.total_calls == 5


def test_calculation_uses_the_analyst_tool():
    result, _ = run({
        "supervisor": [j(next="researcher"), j(next="analyst"), j(next="writer")],
        "researcher": [j(facts=[{"text": "INC-101 was on 12 September 2026. INC-102 was on 3 October 2026.", "source": "05_incidents.txt"}])],
        "analyst": [j(tool="date_diff", start="2026-09-12", end="2026-10-03", unit="days")],
        "writer": ["21 days."],
        "reviewer": [j(supported=True)],
    }, "How many days between INC-101 and INC-102?")
    assert result["agents_run"] == ["researcher", "analyst"]
    assert any("21 days" in f for f in result["findings"])


def test_no_facts_means_no_answer_without_calling_writer_or_reviewer():
    result, llm = run({
        "supervisor": [j(next="researcher"), j(next="writer")],
        "researcher": [j(facts=[])],
        "writer": ["should never be used"],
        "reviewer": [j(supported=True)],
    }, "What is Priya Nair's salary?")
    assert result["answer"] == NO_ANSWER
    assert llm.calls["writer"] == 0 and llm.calls["reviewer"] == 0
    assert result["verified"] is True


def test_reviewer_rejection_triggers_one_rewrite():
    result, llm = run({
        "supervisor": [j(next="researcher"), j(next="writer")],
        "researcher": [FACT],
        "writer": ["Anita Menon.", "Priya Nair."],
        "reviewer": [j(supported=False, problem="Anita Menon is not in the facts"), j(supported=True)],
    })
    assert result["answer"] == "Priya Nair."
    assert result["verified"] is True
    assert llm.calls["writer"] == 2 and llm.calls["reviewer"] == 2


def test_second_rejection_ends_unverified_and_does_not_loop():
    result, llm = run({
        "supervisor": [j(next="researcher"), j(next="writer")],
        "researcher": [FACT],
        "writer": ["wrong"],
        "reviewer": [j(supported=False, problem="still wrong")],
    })
    assert result["verified"] is False
    assert llm.calls["writer"] == 2 and llm.calls["reviewer"] == 2


def test_broken_json_from_every_agent_still_terminates():
    result, _ = run({
        "supervisor": ["not json"],
        "researcher": ["{{{"],
        "writer": ["x"],
        "reviewer": ["nope"],
    })
    assert result["answer"] == NO_ANSWER


def test_empty_question_is_rejected():
    llm = FakeLLM({})
    with pytest.raises(ValueError):
        graph_module.run_question(graph_module.build_graph(llm, fake_index()), "   ")


def test_analyst_failure_is_reported_not_raised():
    result, _ = run({
        "supervisor": [j(next="researcher"), j(next="analyst"), j(next="writer")],
        "researcher": [FACT],
        "analyst": [j(tool="calculator", expression="__import__('os')")],
        "writer": ["Priya Nair."],
        "reviewer": [j(supported=True)],
    })
    assert any("Calculation failed" in step["summary"] for step in result["trace"])
