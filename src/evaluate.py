"""Measure the agent team against a single-model baseline on a fixed set of questions.

Run:  python -m src.evaluate            (all questions, both systems)
      python -m src.evaluate --limit 5  (first five questions only)
"""

import argparse
import json
import sys
import time

from src import config
from src.baseline import baseline_answer
from src.docs_index import build_index
from src.graph import build_graph, run_question
from src.llm import LLM, make_client


def matches(answer: str, expected: list[str]) -> bool:
    """True when every expected item appears in the answer. 'a|b' means either a or b."""
    text = answer.lower()
    return all(any(option.strip().lower() in text for option in item.split("|")) for item in expected)


def load_questions(path=config.EVAL_QUESTIONS) -> list[dict]:
    questions = json.loads(path.read_text(encoding="utf-8"))
    for item in questions:
        missing = {"id", "question", "expected", "needs_calculation"} - set(item)
        if missing:
            raise ValueError(f"question {item.get('id', '?')} is missing {sorted(missing)}")
    return questions


def summarize(rows: list[dict]) -> dict:
    """Aggregate per-question rows into the numbers reported in the README."""
    n = len(rows)
    if n == 0:
        raise ValueError("no results to summarize")

    def rate(values) -> float:
        return sum(values) / n

    summary = {
        "questions": n,
        "agents_correct": sum(r["agents_correct"] for r in rows),
        "baseline_correct": sum(r["baseline_correct"] for r in rows),
        "agents_accuracy": rate(r["agents_correct"] for r in rows),
        "baseline_accuracy": rate(r["baseline_correct"] for r in rows),
        "routing_accuracy": rate(r["routing_correct"] for r in rows),
        "verified_rate": rate(r["verified"] for r in rows),
        "errors": sum(1 for r in rows if r.get("error")),
        "agents_avg_calls": sum(r["agents_calls"] for r in rows) / n,
        "baseline_avg_calls": sum(r["baseline_calls"] for r in rows) / n,
        "agents_avg_seconds": sum(r["agents_seconds"] for r in rows) / n,
        "baseline_avg_seconds": sum(r["baseline_seconds"] for r in rows) / n,
    }
    return summary


def evaluate_question(item: dict, graph, llm: LLM) -> dict:
    row = {"id": item["id"], "question": item["question"], "expected": item["expected"]}
    start, calls = time.time(), llm.total_calls
    try:
        result = run_question(graph, item["question"])
        row.update(agents_answer=result["answer"], verified=result["verified"],
                   routing_correct=("analyst" in result["agents_run"]) == item["needs_calculation"],
                   findings=result["findings"], trace=result["trace"])
    except Exception as err:  # a failed question counts as wrong, and is reported
        row.update(agents_answer="", verified=False, routing_correct=False, error=str(err))
    row["agents_seconds"], row["agents_calls"] = time.time() - start, llm.total_calls - calls

    start, calls = time.time(), llm.total_calls
    try:
        row["baseline_answer"] = baseline_answer(llm, item["question"])
    except Exception as err:
        row["baseline_answer"] = ""
        row["error"] = f"{row.get('error', '')} baseline: {err}".strip()
    row["baseline_seconds"], row["baseline_calls"] = time.time() - start, llm.total_calls - calls

    row["agents_correct"] = matches(row["agents_answer"], item["expected"])
    row["baseline_correct"] = matches(row["baseline_answer"], item["expected"])
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate the agent team against a one-call baseline.")
    parser.add_argument("--limit", type=int, default=None, help="only the first N questions")
    parser.add_argument("--ids", default=None, help="only these question ids, for example q11,q14")
    args = parser.parse_args()

    questions = load_questions()
    if args.ids:
        wanted = {part.strip() for part in args.ids.split(",") if part.strip()}
        unknown = wanted - {q["id"] for q in questions}
        if unknown:
            sys.exit(f"Unknown question id(s): {', '.join(sorted(unknown))}")
        questions = [q for q in questions if q["id"] in wanted]
    questions = questions[: args.limit]
    partial = bool(args.ids or args.limit)
    try:
        client = make_client()
        llm = LLM(client)
        graph = build_graph(llm, build_index(client))
    except Exception as err:
        sys.exit(f"Could not start the evaluation: {err}")

    print(f"Running {len(questions)} questions through both systems (model: {llm.model})...\n")
    rows = []
    for item in questions:
        row = evaluate_question(item, graph, llm)
        rows.append(row)
        mark = lambda ok: "ok " if ok else "WRONG"
        print(f"{row['id']}  agents {mark(row['agents_correct'])}  baseline {mark(row['baseline_correct'])}  {item['question']}")
        if row.get("error"):
            print(f"      error: {row['error']}")

    summary = summarize(rows)
    # A partial run must never overwrite the results of a full run.
    output = config.EVAL_RESULTS_PARTIAL if partial else config.EVAL_RESULTS
    output.write_text(json.dumps({"summary": summary, "rows": rows}, indent=2), encoding="utf-8")
    print("\n" + "-" * 60)
    print(f"Questions:                 {summary['questions']}")
    print(f"Agent team correct:        {summary['agents_correct']}/{summary['questions']}  ({summary['agents_accuracy']:.0%})")
    print(f"Single-call baseline:      {summary['baseline_correct']}/{summary['questions']}  ({summary['baseline_accuracy']:.0%})")
    print(f"Routing correct:           {summary['routing_accuracy']:.0%}  (analyst used exactly when a calculation is needed)")
    print(f"Answers verified:          {summary['verified_rate']:.0%}")
    print(f"Chat calls per question:   agents {summary['agents_avg_calls']:.1f}, baseline {summary['baseline_avg_calls']:.1f}")
    print(f"Seconds per question:      agents {summary['agents_avg_seconds']:.1f}, baseline {summary['baseline_avg_seconds']:.1f}")
    if summary["errors"]:
        print(f"Questions with errors:     {summary['errors']} (counted as wrong)")
    print(f"\nResults saved to {output}")
    if partial:
        for row in rows:
            print(f"\n{row['id']} facts found by the researcher:")
            for fact in row.get("findings", []):
                print(f"  - {fact}")


if __name__ == "__main__":
    main()
