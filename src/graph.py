"""Wire the agents into a LangGraph state graph."""

from langgraph.graph import END, START, StateGraph

from src.agents import State, make_nodes
from src.docs_index import DocIndex
from src.llm import LLM


def build_graph(llm: LLM, index: DocIndex):
    """supervisor -> (researcher | analyst) -> supervisor ... -> writer -> reviewer -> (writer | end)."""
    nodes = make_nodes(llm, index)
    graph = StateGraph(State)
    for name, node in nodes.items():
        graph.add_node(name, node)
    graph.add_edge(START, "supervisor")
    graph.add_conditional_edges(
        "supervisor", lambda state: state["next_agent"],
        {"researcher": "researcher", "analyst": "analyst", "writer": "writer"},
    )
    graph.add_edge("researcher", "supervisor")
    graph.add_edge("analyst", "supervisor")
    graph.add_edge("writer", "reviewer")
    graph.add_conditional_edges("reviewer", lambda state: state["next_agent"], {"writer": "writer", "end": END})
    return graph.compile()


def run_question(graph, question: str) -> dict:
    """Run the team on one question and return the answer with what each agent did."""
    if not question or not question.strip():
        raise ValueError("The question is empty.")
    final = graph.invoke(
        {"question": question.strip(), "findings": [], "agents_run": [], "trace": [], "revisions": 0},
        {"recursion_limit": 30},
    )
    return {
        "answer": final["answer"],
        "findings": final.get("findings", []),
        "agents_run": final.get("agents_run", []),
        "trace": final.get("trace", []),
        "verified": final.get("verified", False),
    }
