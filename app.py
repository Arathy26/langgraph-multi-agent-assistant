"""Web interface for the multi-agent assistant.

Run:  streamlit run app.py
"""

import time

import streamlit as st

from src import config
from src.docs_index import build_index
from src.graph import build_graph, run_question
from src.llm import LLM, make_client
from src.ui_helpers import (
    answer_html,
    answer_state,
    count_rewrites,
    facts_html,
    flow_dot,
    load_eval_summary,
    scoreboard_html,
    scoreboard_note,
    stats_html,
    team_html,
    trace_html,
)

EXAMPLES = [
    "Who leads the team that runs Fleet Hub?",
    "How many days passed between incident INC-101 and incident INC-102?",
    "Which teams report to the CTO, and in which city does each one work?",
    "What is Priya Nair's salary?",
]

st.set_page_config(page_title="Multi-Agent Assistant", page_icon="🧭", layout="wide")
st.markdown(
    """
<style>
  header[data-testid="stHeader"] { height: 0; background: transparent; }
  [data-testid="stToolbar"] { display: none; }
  .block-container { padding: 1.2rem 2rem .5rem; max-width: 1400px; }
  .hero { background: linear-gradient(135deg, #0f766e 0%, #4f46e5 60%, #7c3aed 100%);
          border-radius: 18px; padding: 1.2rem 1.7rem; color: #fff; margin-bottom: 1.3rem; }
  .hero h1 { margin: 0; font-size: 1.7rem; color: #fff; padding: 0; }
  .hero p { margin: .35rem 0 0; font-size: .95rem; opacity: .92; }
  .pill { display: inline-block; background: rgba(255,255,255,.18); border-radius: 999px;
          padding: .1rem .65rem; margin: .7rem .4rem 0 0; font-size: .76rem; }
  .label { color: #64748b; font-size: .72rem; text-transform: uppercase; letter-spacing: .06em; margin: .6rem 0 .5rem; }
  div[data-testid="stButton"] button { height: auto; min-height: 2.6rem; padding: .3rem .6rem; }
  div[data-testid="stButton"] button p { white-space: normal; overflow: visible; text-overflow: clip;
                                         line-height: 1.25; font-size: .8rem; }
  div[data-testid="stForm"] { padding: 0; }

  /* team cards */
  .team { display: grid; grid-template-columns: repeat(5, 1fr); gap: .9rem; margin-bottom: 1rem; }
  .agent-card { background: #fff; border: 1px solid #e2e8f0; border-top: 4px solid #4f46e5; border-radius: 14px;
                padding: .9rem 1rem; box-shadow: 0 2px 10px rgba(15,23,42,.04); }
  .agent-head { display: flex; align-items: center; gap: .4rem; }
  .agent-emoji { font-size: 1.4rem; }
  .agent-name { font-weight: 700; }
  .agent-role { color: #475569; font-size: .85rem; margin-top: .4rem; line-height: 1.4; }
  .howto { color: #64748b; font-size: .9rem; line-height: 1.55; max-width: 62rem; }

  /* answer card */
  .answer { background: #fff; border: 1px solid #e2e8f0; border-left: 6px solid #4f46e5; border-radius: 12px;
            padding: 1rem 1.2rem; margin-bottom: 1rem; box-shadow: 0 4px 14px rgba(79,70,229,.08); }
  .answer.verified { border-left-color: #059669; box-shadow: 0 4px 14px rgba(5,150,105,.10); }
  .answer.unverified { border-left-color: #d97706; box-shadow: 0 4px 14px rgba(217,119,6,.12); }
  .answer.refused { border-left-color: #94a3b8; background: #f8fafc; box-shadow: none; }
  .answer-text { font-size: 1.1rem; line-height: 1.55; color: #0f172a; margin-top: .6rem; }
  .answer-note { color: #64748b; font-size: .8rem; margin-top: .6rem; }
  .badge { display: inline-block; border-radius: 999px; padding: .1rem .65rem; font-size: .75rem; font-weight: 700; }
  .badge.verified { background: #d1fae5; color: #047857; }
  .badge.unverified { background: #fef3c7; color: #b45309; }
  .badge.refused { background: #e2e8f0; color: #475569; }
  .stats { display: grid; grid-template-columns: repeat(4, 1fr); gap: .7rem; }
  .stat { background: #fff; border: 1px solid #e2e8f0; border-radius: 10px; text-align: center; padding: .6rem 0; }
  .stat-n { font-size: 1.3rem; font-weight: 800; color: #0f172a; line-height: 1.1; }
  .stat-l { color: #64748b; font-size: .7rem; text-transform: uppercase; letter-spacing: .05em; }

  /* details panel (right side) */
  .scroll { max-height: 400px; overflow-y: auto; padding-right: .3rem; }
  .timeline { margin: .2rem 0; }
  .tl-item { display: flex; gap: .8rem; position: relative; padding-bottom: .7rem; }
  .tl-item:not(:last-child)::before { content: ""; position: absolute; left: .9rem; top: 1.9rem; bottom: -.1rem;
                                      width: 2px; background: #e2e8f0; }
  .tl-dot { min-width: 1.85rem; height: 1.85rem; border-radius: 50%; display: flex; align-items: center;
            justify-content: center; font-size: .9rem; box-shadow: 0 2px 6px rgba(15,23,42,.15); }
  .tl-body { background: #fff; border: 1px solid #e2e8f0; border-radius: 10px; padding: .45rem .85rem; flex: 1; }
  .tl-head { display: flex; justify-content: space-between; align-items: baseline; font-size: .88rem; }
  .tl-num { color: #94a3b8; font-size: .7rem; }
  .tl-text { color: #334155; font-size: .84rem; }
  .fact { background: #fff; border: 1px solid #e2e8f0; border-left: 4px solid #0891b2; border-radius: 10px;
          padding: .6rem .9rem; margin-bottom: .6rem; color: #1e293b; font-size: .9rem; }
  .src { display: inline-block; background: #ecfeff; color: #0e7490; border-radius: 999px; padding: .05rem .6rem;
         margin-top: .3rem; font-size: .74rem; }

  /* sidebar scoreboard */
  .scoreboard { display: grid; grid-template-columns: 1fr 1fr; gap: .6rem; margin-bottom: .6rem; }
  .score { background: #fff; border: 1px solid #e2e8f0; border-top: 4px solid #4f46e5; border-radius: 12px;
           padding: .5rem .6rem; text-align: center; }
  .score-title { color: #64748b; font-size: .7rem; text-transform: uppercase; letter-spacing: .05em; }
  .score-big { font-size: 1.5rem; font-weight: 800; }
  .score-small { color: #475569; font-size: .74rem; line-height: 1.3; }
</style>
<div class="hero">
  <h1>🧭 Multi-Agent Assistant</h1>
  <p>Five agents answer questions about Lumora Robotics, and a reviewer checks every answer against the facts.</p>
  <span class="pill">LangGraph</span><span class="pill">Supervisor pattern</span>
  <span class="pill">Tool use</span><span class="pill">Reviewer loop</span><span class="pill">Evaluated</span>
</div>
""",
    unsafe_allow_html=True,
)


@st.cache_resource
def get_graph():
    """Build the embeddings index and the agent graph once, not on every click."""
    client = make_client()
    return build_graph(LLM(client), build_index(client))


with st.sidebar:
    st.markdown("### Try an example")
    for example in EXAMPLES:
        if st.button(example, use_container_width=True, key=f"ex-{example}"):
            st.session_state["question"] = example
            st.session_state["run"] = True
    summary = load_eval_summary(config.EVAL_RESULTS)
    if summary:
        st.markdown("### Measured results")
        st.markdown(scoreboard_html(summary), unsafe_allow_html=True)
        st.caption(scoreboard_note(summary))

with st.form("ask-form", border=False):
    ask_col, button_col = st.columns([6, 1])
    ask_col.text_input("Your question", key="question", label_visibility="collapsed",
                       placeholder="Ask about Lumora Robotics, for example: Who leads the team that runs Fleet Hub?")
    submitted = button_col.form_submit_button("Ask", type="primary", use_container_width=True)
if submitted:
    st.session_state["run"] = True

question = (st.session_state.get("question") or "").strip()
if st.session_state.pop("run", False) and question:
    try:
        started = time.perf_counter()
        with st.spinner("The agents are working..."):
            result = run_question(get_graph(), question)
        st.session_state["last"] = {"question": question, "result": result,
                                    "seconds": time.perf_counter() - started}
    except Exception as err:  # show any failure on the page instead of a stack trace
        st.session_state.pop("last", None)
        st.error(f"Something went wrong: {err}")

last = st.session_state.get("last")
if not last:
    st.markdown('<div class="label">Meet the team</div>', unsafe_allow_html=True)
    st.markdown(team_html(), unsafe_allow_html=True)
    st.markdown(
        '<div class="howto">The supervisor picks who works next. The researcher and the analyst collect facts, '
        'the writer answers from those facts only, and the reviewer checks the answer against them and can send '
        'it back once. Pick an example on the left or type your own question.</div>',
        unsafe_allow_html=True,
    )
else:
    result = last["result"]
    state = answer_state(result["answer"], result["verified"], result["findings"])
    left, right = st.columns([5, 6], gap="medium")
    with left:
        st.markdown('<div class="label">Answer</div>', unsafe_allow_html=True)
        st.markdown(answer_html(result["answer"], state), unsafe_allow_html=True)
        st.markdown(stats_html(len(set(step["agent"] for step in result["trace"])), len(result["trace"]),
                               count_rewrites(result["trace"]), last["seconds"]), unsafe_allow_html=True)
    with right:
        timeline_tab, graph_tab, facts_tab = st.tabs(["What the agents did", "Agent graph", "Facts used"])
        with timeline_tab:
            st.markdown(f'<div class="scroll">{trace_html(result["trace"])}</div>', unsafe_allow_html=True)
        with graph_tab:
            st.graphviz_chart(flow_dot(result["agents_run"]), use_container_width=True)
            st.caption("Coloured boxes worked on this question; grey ones were not needed.")
        with facts_tab:
            if result["findings"]:
                st.markdown(f'<div class="scroll">{facts_html(result["findings"])}</div>', unsafe_allow_html=True)
            else:
                st.info("No facts were found for this question.")
