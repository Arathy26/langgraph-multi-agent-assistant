"""The agents of the team. Each node reads the shared state and returns only what it changes."""

from typing import TypedDict

from src import tools
from src.docs_index import DocIndex
from src.llm import LLM

NO_ANSWER = "I do not have enough information to answer that."
WORKERS = ("researcher", "analyst")
MAX_REVISIONS = 1


class State(TypedDict, total=False):
    question: str
    findings: list[str]
    agents_run: list[str]
    next_agent: str
    answer: str
    feedback: str
    revisions: int
    verified: bool
    trace: list[dict]


SUPERVISOR_PROMPT = """You are the supervisor of a small team that answers questions about a company.
The team:
- researcher: searches the company documents and extracts the relevant facts.
- analyst: does arithmetic and date calculations on facts that were already found.
- writer: writes the final answer from the facts.

Decide who works next. Reply with a JSON object: {"next": "researcher" | "analyst" | "writer", "reason": "<short reason>"}.
Rules:
- Start with the researcher unless facts have already been collected.
- Use the analyst only when the question needs a calculation (a count, a sum, the difference between dates or years) and the facts it needs are already collected.
- Choose the writer when the facts are enough to answer, or when the documents have nothing relevant."""

RESEARCHER_PROMPT = """You are the researcher. From the passages, extract the facts that help answer the question.
Rules:
- Copy facts from the passages. Do not add anything from your own knowledge.
- One short sentence per fact. Keep names, dates and numbers exactly as written.
- If no passage helps, return an empty list.
Reply with a JSON object: {"facts": [{"text": "<fact>", "source": "<file name>"}]}"""

ANALYST_PROMPT = """You are the analyst. Decide whether the question needs a calculation, using only numbers and dates from the facts or the question.
Reply with ONE JSON object, one of:
- {"tool": "calculator", "expression": "2026 - 2019"}   (plain arithmetic with numbers only)
- {"tool": "date_diff", "start": "2026-09-12", "end": "2026-10-03", "unit": "days"}   (unit: days, weeks or years; dates as YYYY-MM-DD)
- {"tool": "none"}   (no calculation needed)"""

WRITER_PROMPT = f"""You are the writer. Answer the question using ONLY the facts provided.
Rules:
- Be brief: one to three sentences.
- Do not use outside knowledge and do not guess.
- If the facts do not contain the answer, reply exactly: {NO_ANSWER}
- End with a line starting with "Sources:" that lists the file names of the facts you used (calculations need no source)."""

REVIEWER_PROMPT = """You are the reviewer. Check the answer against the facts.
The answer is supported only if every claim in it is stated in the facts or follows directly from them (including the calculations).
It is NOT supported if it contains a claim that no fact states, or if it says there is not enough information although the facts clearly contain the answer.
Reply with a JSON object: {"supported": true | false, "problem": "<what is wrong, empty if supported>"}"""


def event(agent: str, summary: str) -> dict:
    return {"agent": agent, "summary": summary}


def numbered(items: list[str]) -> str:
    return "\n".join(f"{i}. {item}" for i, item in enumerate(items, start=1)) or "(none yet)"


def choose_next(requested, agents_run: list[str], findings: list[str]) -> str:
    """Apply the safety rules to the supervisor's choice so the loop always ends."""
    choice = requested if requested in (*WORKERS, "writer") else None
    if choice is None or choice in agents_run:
        choice = "writer" if "researcher" in agents_run else "researcher"
    if choice == "analyst" and not findings:
        choice = "writer" if "researcher" in agents_run else "researcher"
    return choice


def clean_facts(raw) -> list[str]:
    """Turn the researcher's JSON into readable fact strings; ignore anything malformed."""
    facts = []
    for item in raw if isinstance(raw, list) else []:
        if isinstance(item, dict):
            text, source = str(item.get("text", "")).strip(), str(item.get("source", "")).strip()
        else:
            text, source = str(item).strip(), ""
        if text:
            facts.append(f"{text} (source: {source})" if source else text)
    return facts


def make_nodes(llm: LLM, index: DocIndex, top_k: int = 4) -> dict:
    def safe_json(role: str, system: str, user: str) -> dict:
        try:
            return llm.ask_json(role, system, user)
        except ValueError:
            return {}

    def supervisor(state: State) -> dict:
        run, findings = state.get("agents_run", []), state.get("findings", [])
        user = (
            f"Question: {state['question']}\n\nAgents that already worked: {', '.join(run) or 'none'}\n\n"
            f"Facts collected so far:\n{numbered(findings)}"
        )
        data = safe_json("supervisor", SUPERVISOR_PROMPT, user)
        choice = choose_next(data.get("next"), run, findings)
        reason = str(data.get("reason", "")).strip()
        summary = f"Next: {choice}" + (f" - {reason}" if reason else "")
        return {"next_agent": choice, "trace": state.get("trace", []) + [event("supervisor", summary)]}

    def researcher(state: State) -> dict:
        hits = index.search(state["question"], k=top_k)
        passages = "\n\n".join(f"[{i}] (file: {p.source}) {p.text}" for i, (p, _) in enumerate(hits, start=1))
        data = safe_json("researcher", RESEARCHER_PROMPT, f"Question: {state['question']}\n\nPassages:\n{passages}")
        new = [fact for fact in clean_facts(data.get("facts")) if fact not in state.get("findings", [])]
        summary = f"Found {len(new)} fact(s) in {len(hits)} passages" if new else "Found nothing relevant"
        return {
            "findings": state.get("findings", []) + new,
            "agents_run": state.get("agents_run", []) + ["researcher"],
            "trace": state.get("trace", []) + [event("researcher", summary)],
        }

    def analyst(state: State) -> dict:
        findings = state.get("findings", [])
        data = safe_json("analyst", ANALYST_PROMPT, f"Question: {state['question']}\n\nFacts:\n{numbered(findings)}")
        try:
            result = tools.run_tool(data)
        except tools.ToolError as err:
            result, summary = None, f"Calculation failed: {err}"
        else:
            summary = result or "No calculation needed"
        return {
            "findings": findings + ([result] if result else []),
            "agents_run": state.get("agents_run", []) + ["analyst"],
            "trace": state.get("trace", []) + [event("analyst", summary)],
        }

    def writer(state: State) -> dict:
        findings = state.get("findings", [])
        if not findings:
            answer = NO_ANSWER  # nothing was found: do not ask the model to answer from nothing
        else:
            user = f"Question: {state['question']}\n\nFacts:\n{numbered(findings)}"
            if state.get("feedback"):
                user += f"\n\nYour previous answer was rejected by the reviewer: {state['feedback']}\nWrite a corrected answer."
            answer = llm.ask("writer", WRITER_PROMPT, user) or NO_ANSWER
        return {"answer": answer, "trace": state.get("trace", []) + [event("writer", "Wrote an answer")]}

    def reviewer(state: State) -> dict:
        findings, trace = state.get("findings", []), state.get("trace", [])
        if not findings:
            return {"verified": True, "feedback": "", "next_agent": "end",
                    "trace": trace + [event("reviewer", "No facts, nothing to check")]}
        user = f"Question: {state['question']}\n\nFacts:\n{numbered(findings)}\n\nAnswer:\n{state['answer']}"
        data = safe_json("reviewer", REVIEWER_PROMPT, user)
        supported = data.get("supported")
        problem = str(data.get("problem", "")).strip()
        if supported is True:
            return {"verified": True, "feedback": "", "next_agent": "end",
                    "trace": trace + [event("reviewer", "Approved: every claim is supported")]}
        revisions = state.get("revisions", 0)
        if supported is False and revisions < MAX_REVISIONS:
            return {"verified": False, "feedback": problem or "The answer is not supported by the facts.",
                    "revisions": revisions + 1, "next_agent": "writer",
                    "trace": trace + [event("reviewer", f"Rejected: {problem or 'not supported'}")]}
        note = "Rejected again, answer kept but not verified" if supported is False else "Review unclear, answer not verified"
        return {"verified": False, "feedback": "", "next_agent": "end", "trace": trace + [event("reviewer", note)]}

    return {"supervisor": supervisor, "researcher": researcher, "analyst": analyst, "writer": writer, "reviewer": reviewer}
