import json

import pytest
from fakes import FakeLLM, fake_index, j

from src import evaluate, graph as graph_module


def test_matches_requires_all_items_and_supports_alternatives():
    assert evaluate.matches("The cause was a failed migration, three hours.", ["three hours|3 hours", "migration"])
    assert not evaluate.matches("Three hours.", ["three hours", "migration"])
    assert evaluate.matches("It was 3 hours", ["three hours|3 hours"])
    assert evaluate.matches("PRIYA NAIR", ["priya nair"])


def test_summarize_rates_and_empty_input():
    rows = [
        {"agents_correct": True, "baseline_correct": False, "routing_correct": True, "verified": True,
         "agents_calls": 5, "baseline_calls": 1, "agents_seconds": 4.0, "baseline_seconds": 1.0},
        {"agents_correct": False, "baseline_correct": False, "routing_correct": True, "verified": False,
         "agents_calls": 7, "baseline_calls": 1, "agents_seconds": 6.0, "baseline_seconds": 1.0, "error": "boom"},
    ]
    summary = evaluate.summarize(rows)
    assert summary["agents_accuracy"] == 0.5 and summary["baseline_accuracy"] == 0.0
    assert summary["agents_avg_calls"] == 6 and summary["errors"] == 1
    with pytest.raises(ValueError):
        evaluate.summarize([])


def test_question_file_is_valid_and_consistent():
    questions = evaluate.load_questions()
    ids = [q["id"] for q in questions]
    assert len(ids) == len(set(ids)) >= 15
    assert any(q["needs_calculation"] for q in questions)
    assert any(q["expected"] == ["do not have enough information"] for q in questions)


def test_load_questions_reports_missing_fields(tmp_path):
    path = tmp_path / "q.json"
    path.write_text(json.dumps([{"id": "x", "question": "q"}]), encoding="utf-8")
    with pytest.raises(ValueError):
        evaluate.load_questions(path)


def test_evaluate_question_counts_calls_and_scores(monkeypatch):
    llm = FakeLLM({
        "supervisor": [j(next="researcher"), j(next="writer")],
        "researcher": [j(facts=[{"text": "Priya Nair leads Fleet Hub's team.", "source": "02_teams.txt"}])],
        "writer": ["Priya Nair."],
        "reviewer": [j(supported=True)],
        "baseline": ["Priya Nair."],
    })
    monkeypatch.setattr(evaluate, "baseline_answer", lambda llm_, q: llm_.ask("baseline", "", q))
    graph = graph_module.build_graph(llm, fake_index())
    row = evaluate.evaluate_question(
        {"id": "q", "question": "Who leads?", "expected": ["Priya Nair"], "needs_calculation": False}, graph, llm)
    assert row["agents_correct"] and row["baseline_correct"] and row["routing_correct"]
    assert row["agents_calls"] == 5 and row["baseline_calls"] == 1


def test_failure_is_recorded_as_wrong_not_raised():
    class Boom:
        def invoke(self, *args, **kwargs):
            raise RuntimeError("network down")

    llm = FakeLLM({"baseline": ["x"]})
    row = evaluate.evaluate_question(
        {"id": "q", "question": "Who?", "expected": ["a"], "needs_calculation": False}, Boom(), llm)
    assert row["agents_correct"] is False and "network down" in row["error"]


def test_row_keeps_findings_and_trace_for_debugging():
    llm = FakeLLM({
        "supervisor": [j(next="researcher"), j(next="writer")],
        "researcher": [j(facts=[{"text": "Priya Nair leads Fleet Hub's team.", "source": "02_teams.txt"}])],
        "writer": ["Priya Nair."], "reviewer": [j(supported=True)], "baseline": ["x"],
    })
    graph = graph_module.build_graph(llm, fake_index())
    row = evaluate.evaluate_question(
        {"id": "q", "question": "Who?", "expected": ["Priya"], "needs_calculation": False}, graph, llm)
    assert row["findings"] == ["Priya Nair leads Fleet Hub's team. (source: 02_teams.txt)"]
    assert row["trace"][0]["agent"] == "supervisor"
