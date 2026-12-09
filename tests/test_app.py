"""Run the Streamlit page with a fake graph and check that it renders without errors."""

from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

from src import docs_index, graph as graph_module, llm as llm_module  # noqa: E402

APP = Path(__file__).resolve().parent.parent / "app.py"


def patch_services(monkeypatch, result):
    monkeypatch.setattr(llm_module, "make_client", lambda: object())
    monkeypatch.setattr(llm_module, "LLM", lambda client: object())
    monkeypatch.setattr(docs_index, "build_index", lambda client: object())
    monkeypatch.setattr(graph_module, "build_graph", lambda llm, index: "graph")
    monkeypatch.setattr(graph_module, "run_question", lambda g, q: result)


def ask(app):
    return next(b for b in app.button if b.label == "Ask")


def page_html(app):
    return " ".join(m.value for m in app.markdown)


def test_first_page_shows_the_team(monkeypatch):
    patch_services(monkeypatch, {})
    app = AppTest.from_file(str(APP), default_timeout=30).run()
    assert not app.exception
    assert "Meet the team" in page_html(app)


def test_page_renders_and_shows_the_answer(monkeypatch):
    patch_services(monkeypatch, {
        "answer": "Priya <b>Nair</b>.", "findings": ["Priya Nair leads the team (source: 02_teams.txt)"],
        "agents_run": ["researcher"], "verified": True,
        "trace": [{"agent": "supervisor", "summary": "Next: researcher"},
                  {"agent": "reviewer", "summary": "Approved: every claim is supported"}]})
    app = AppTest.from_file(str(APP), default_timeout=30).run()
    assert not app.exception
    app.text_input(key="question").set_value("Who leads Fleet Hub?")
    ask(app).click().run()
    assert not app.exception
    html = page_html(app)
    assert "Priya &lt;b&gt;Nair&lt;/b&gt;." in html
    assert "Verified" in html and "02_teams.txt" in html
    assert "Meet the team" not in html
    assert 'class="stats"' in html and "Rewrites" in html


def test_refusal_is_shown_as_such(monkeypatch):
    patch_services(monkeypatch, {
        "answer": "I do not have enough information to answer that.", "findings": [], "agents_run": ["researcher"],
        "verified": True, "trace": [{"agent": "researcher", "summary": "Found nothing relevant"}]})
    app = AppTest.from_file(str(APP), default_timeout=30).run()
    app.text_input(key="question").set_value("What is Priya Nair's salary?")
    ask(app).click().run()
    assert not app.exception
    assert "No answer in the documents" in page_html(app)
