"""The comparison system: one language model call with every document in the prompt, no agents, no tools."""

from src import config
from src.agents import NO_ANSWER
from src.docs_index import load_passages
from src.llm import LLM

BASELINE_PROMPT = f"""Answer the question using ONLY the documents below. Be brief.
If the documents do not contain the answer, reply exactly: {NO_ANSWER}

Documents:
{{documents}}"""


def baseline_answer(llm: LLM, question: str, docs_dir=config.DOCS_DIR) -> str:
    documents = "\n\n".join(f"({p.source}) {p.text}" for p in load_passages(docs_dir))
    return llm.ask("baseline", BASELINE_PROMPT.format(documents=documents), question) or NO_ANSWER
