"""Helpers for the web page that need no Streamlit, so they can be tested."""

import json
import re
from html import escape
from pathlib import Path

from src.agents import NO_ANSWER

# agent -> (emoji, colour, what it does). The colours are used in the cards, the timeline and the graph.
AGENTS = {
    "supervisor": ("🧭", "#4f46e5", "Decides which agent works next"),
    "researcher": ("🔎", "#0891b2", "Searches the documents and pulls out the relevant facts"),
    "analyst": ("🧮", "#d97706", "Does the arithmetic and date maths with safe tools"),
    "writer": ("✍️", "#059669", "Writes the answer from the facts only"),
    "reviewer": ("✅", "#db2777", "Checks every claim and can ask for one rewrite"),
}
FALLBACK_STYLE = ("•", "#64748b", "")
UNVISITED_FILL = "#f1f5f9"

FLOW_EDGES = [
    ("question", "supervisor"),
    ("supervisor", "researcher"),
    ("researcher", "supervisor"),
    ("supervisor", "analyst"),
    ("analyst", "supervisor"),
    ("supervisor", "writer"),
    ("writer", "reviewer"),
    ("reviewer", "answer"),
]


def agent_style(agent: str) -> tuple[str, str, str]:
    return AGENTS.get(agent, FALLBACK_STYLE)


def flow_dot(agents_run: list[str]) -> str:
    """Graphviz description of the agent graph; agents that worked on this question get their own colour."""
    visited = set(agents_run) | {"supervisor", "writer", "reviewer"}
    lines = [
        "digraph {", 'rankdir=LR; bgcolor="transparent"; nodesep=0.35; ranksep=0.55;',
        'node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=13, margin="0.2,0.12", '
        f'fillcolor="{UNVISITED_FILL}", color="#cbd5e1", fontcolor="#64748b"];',
        'edge [color="#94a3b8", arrowsize=0.7];',
    ]
    for name, (_, color, _) in AGENTS.items():
        if name in visited:
            lines.append(f'{name} [fillcolor="{color}", color="{color}", fontcolor="white", penwidth=1.5];')
    lines.append('question [shape=oval, label="question", fillcolor="#ffffff"];')
    lines.append('answer [shape=oval, label="answer", fillcolor="#ffffff"];')
    lines += [f"{a} -> {b};" for a, b in FLOW_EDGES]
    lines.append("}")
    return "\n".join(lines)


def team_html() -> str:
    """The five agents as compact cards, shown before the first question."""
    cards = "".join(
        f'<div class="agent-card" style="border-top-color:{color}">'
        f'<div class="agent-head"><span class="agent-emoji">{emoji}</span>'
        f'<span class="agent-name" style="color:{color}">{name.title()}</span></div>'
        f'<div class="agent-role">{escape(role)}</div></div>'
        for name, (emoji, color, role) in AGENTS.items()
    )
    return f'<div class="team">{cards}</div>'


def stats_html(agents: int, steps: int, rewrites: int, seconds: float) -> str:
    """Four small numbers about the run, in one strip."""
    items = [("Agents", str(agents)), ("Steps", str(steps)), ("Rewrites", str(rewrites)), ("Seconds", f"{seconds:.1f}")]
    cells = "".join(f'<div class="stat"><div class="stat-n">{value}</div><div class="stat-l">{label}</div></div>'
                    for label, value in items)
    return f'<div class="stats">{cells}</div>'


def trace_html(trace: list[dict]) -> str:
    """The steps the agents took, as a coloured timeline (all text is escaped)."""
    items = ""
    for number, step in enumerate(trace, start=1):
        emoji, color, _ = agent_style(step["agent"])
        items += (
            f'<div class="tl-item"><div class="tl-dot" style="background:{color}">{emoji}</div>'
            f'<div class="tl-body"><div class="tl-head"><b style="color:{color}">{escape(step["agent"].title())}</b>'
            f'<span class="tl-num">step {number}</span></div>'
            f'<div class="tl-text">{escape(step["summary"])}</div></div></div>'
        )
    return f'<div class="timeline">{items}</div>'


def count_rewrites(trace: list[dict]) -> int:
    """How many times the reviewer sent the answer back to the writer."""
    return sum(1 for step in trace if step["agent"] == "reviewer" and step["summary"].startswith("Rejected:"))


def answer_state(answer: str, verified: bool, findings: list[str]) -> str:
    """'refused' (nothing found, the team declined), 'verified' or 'unverified'."""
    if answer.strip() == NO_ANSWER and not findings:
        return "refused"
    return "verified" if verified else "unverified"


BADGES = {
    "verified": ("✓ Verified", "The reviewer checked every claim against the facts."),
    "unverified": ("⚠ Not verified", "The reviewer could not confirm this answer. Treat it with care."),
    "refused": ("No answer in the documents", "The team found no supporting facts, so it declined to guess."),
}


def answer_html(answer: str, state: str) -> str:
    """The answer card with a status badge. The answer text is escaped."""
    badge, note = BADGES[state]
    body = escape(answer).replace("\n", "<br>")
    return (
        f'<div class="answer {state}"><div class="badge {state}">{badge}</div>'
        f'<div class="answer-text">{body}</div><div class="answer-note">{note}</div></div>'
    )


def split_fact(fact: str) -> tuple[str, str]:
    """Split 'text (source: file.txt)' into the text and the source ('' when there is none)."""
    match = re.match(r"^(.*)\(source:\s*([^()]*)\)\s*$", fact, flags=re.DOTALL)
    if not match:
        return fact.strip(), ""
    return match.group(1).strip(), match.group(2).strip()


def facts_html(findings: list[str]) -> str:
    """The facts the team used, each with its source document as a chip (text is escaped)."""
    cards = ""
    for fact in findings:
        text, source = split_fact(fact)
        chip = f'<span class="src">📄 {escape(source)}</span>' if source else ""
        cards += f'<div class="fact"><div>{escape(text)}</div>{chip}</div>'
    return f'<div class="facts">{cards}</div>'


EVAL_KEYS = ("questions", "agents_correct", "baseline_correct", "agents_avg_calls",
             "baseline_avg_calls", "agents_avg_seconds", "baseline_avg_seconds")


def load_eval_summary(path: Path) -> dict | None:
    """The saved evaluation summary, or None when the evaluation has not been run on this machine."""
    try:
        summary = json.loads(Path(path).read_text(encoding="utf-8"))["summary"]
    except (OSError, ValueError, KeyError, TypeError):
        return None
    return summary if isinstance(summary, dict) and all(key in summary for key in EVAL_KEYS) else None


def scoreboard_html(summary: dict) -> str:
    """Agent team against the single-call baseline, with the numbers from the saved evaluation."""
    total = summary["questions"]

    def column(title: str, correct: int, calls: float, seconds: float, color: str) -> str:
        return (
            f'<div class="score" style="border-top-color:{color}"><div class="score-title">{title}</div>'
            f'<div class="score-big" style="color:{color}">{correct}/{total}</div>'
            f'<div class="score-small">{calls:.1f} calls<br>{seconds:.1f} s per question</div></div>'
        )

    return (
        '<div class="scoreboard">'
        + column("Agent team", summary["agents_correct"], summary["agents_avg_calls"],
                 summary["agents_avg_seconds"], "#4f46e5")
        + column("Single call", summary["baseline_correct"], summary["baseline_avg_calls"],
                 summary["baseline_avg_seconds"], "#0891b2")
        + "</div>"
    )


def scoreboard_note(summary: dict) -> str:
    """One honest sentence under the scoreboard, worded from the saved numbers."""
    total = summary["questions"]
    agents, baseline = summary["agents_correct"], summary["baseline_correct"]
    if agents == baseline:
        verdict = f"Both got {agents} of {total} right"
    else:
        verdict = f"The agent team got {agents} of {total} right and the single call got {baseline}"
    return f"One run on {total} questions written by the project author. {verdict}. Details are in the README."
