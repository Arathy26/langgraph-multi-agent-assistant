import json

from src import ui_helpers
from src.agents import NO_ANSWER


def test_flow_dot_marks_visited_agents_with_their_own_colour():
    dot = ui_helpers.flow_dot(["researcher"])
    assert 'researcher [fillcolor="#0891b2"' in dot
    assert "analyst [fillcolor" not in dot
    assert "supervisor -> researcher;" in dot
    assert 'analyst [fillcolor="#d97706"' in ui_helpers.flow_dot(["researcher", "analyst"])


def test_trace_html_escapes_text():
    html = ui_helpers.trace_html([{"agent": "researcher", "summary": "<script>x</script>"}])
    assert "<script>" not in html and "&lt;script&gt;" in html
    assert "step 1" in html and "Researcher" in html


def test_trace_html_handles_an_unknown_agent():
    assert "Planner" in ui_helpers.trace_html([{"agent": "planner", "summary": "hi"}])


def test_team_html_lists_all_five_agents():
    html = ui_helpers.team_html()
    for name in ("Supervisor", "Researcher", "Analyst", "Writer", "Reviewer"):
        assert name in html


def test_count_rewrites_counts_only_reviewer_rejections():
    trace = [
        {"agent": "reviewer", "summary": "Rejected: missing a team"},
        {"agent": "writer", "summary": "Rejected: not a reviewer step"},
        {"agent": "reviewer", "summary": "Approved: every claim is supported"},
        {"agent": "reviewer", "summary": "Rejected again, answer kept but not verified"},
    ]
    assert ui_helpers.count_rewrites(trace) == 1


def test_answer_state():
    assert ui_helpers.answer_state("Priya Nair.", True, ["fact"]) == "verified"
    assert ui_helpers.answer_state("Priya Nair.", False, ["fact"]) == "unverified"
    assert ui_helpers.answer_state(NO_ANSWER, True, []) == "refused"
    # an answer that says "not enough information" although facts were found is not called a refusal
    assert ui_helpers.answer_state(NO_ANSWER, False, ["fact"]) == "unverified"


def test_answer_html_escapes_and_shows_the_badge():
    html = ui_helpers.answer_html("<b>x</b>\nsecond", "verified")
    assert "<b>x</b>" not in html and "&lt;b&gt;x&lt;/b&gt;<br>second" in html
    assert "Verified" in html and 'class="answer verified"' in html


def test_split_fact():
    assert ui_helpers.split_fact("Priya leads Fleet Hub (source: 02_teams.txt)") == ("Priya leads Fleet Hub", "02_teams.txt")
    assert ui_helpers.split_fact("Fact with (brackets) (source: a.txt)") == ("Fact with (brackets)", "a.txt")
    assert ui_helpers.split_fact("21 days between the incidents") == ("21 days between the incidents", "")


def test_facts_html_escapes_and_shows_the_source():
    html = ui_helpers.facts_html(["<i>x</i> (source: <a>.txt)"])
    assert "<i>" not in html and "&lt;i&gt;x&lt;/i&gt;" in html
    assert "📄" in html


def test_load_eval_summary(tmp_path):
    good = {"summary": {"questions": 18, "agents_correct": 17, "baseline_correct": 17, "agents_avg_calls": 5.1,
                        "baseline_avg_calls": 1.0, "agents_avg_seconds": 7.0, "baseline_avg_seconds": 1.1}}
    path = tmp_path / "results.json"
    path.write_text(json.dumps(good))
    assert ui_helpers.load_eval_summary(path)["agents_correct"] == 17
    path.write_text(json.dumps({"summary": {"questions": 3}}))
    assert ui_helpers.load_eval_summary(path) is None
    path.write_text("not json")
    assert ui_helpers.load_eval_summary(path) is None
    assert ui_helpers.load_eval_summary(tmp_path / "missing.json") is None


def test_scoreboard_html_and_note():
    summary = {"questions": 18, "agents_correct": 17, "baseline_correct": 15, "agents_avg_calls": 5.1,
               "baseline_avg_calls": 1.0, "agents_avg_seconds": 7.0, "baseline_avg_seconds": 1.1}
    html = ui_helpers.scoreboard_html(summary)
    assert "17/18" in html and "15/18" in html and "5.1 calls" in html
    assert "agent team got 17 of 18" in ui_helpers.scoreboard_note(summary)
    assert "Both got 17 of 18" in ui_helpers.scoreboard_note({**summary, "baseline_correct": 17})


def test_stats_html():
    html = ui_helpers.stats_html(4, 5, 1, 7.04)
    assert ">4<" in html and ">5<" in html and ">1<" in html and ">7.0<" in html
