"""Ask the agent team one question from the command line.

Run:  python -m src.ask "Who leads the team that runs Fleet Hub?" --trace
"""

import argparse
import sys

from src.docs_index import build_index
from src.graph import build_graph, run_question
from src.llm import LLM, make_client


def main() -> None:
    parser = argparse.ArgumentParser(description="Ask the multi-agent assistant a question.")
    parser.add_argument("question")
    parser.add_argument("--trace", action="store_true", help="show what each agent did")
    args = parser.parse_args()

    try:
        client = make_client()
        graph = build_graph(LLM(client), build_index(client))
        result = run_question(graph, args.question)
    except Exception as err:
        sys.exit(f"Could not answer: {err}")

    if args.trace:
        for step in result["trace"]:
            print(f"  [{step['agent']}] {step['summary']}")
        print()
    print(result["answer"])
    if not result["verified"]:
        print("\n(Note: the reviewer could not verify this answer.)")


if __name__ == "__main__":
    main()
