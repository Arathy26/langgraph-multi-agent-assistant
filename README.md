# Multi-Agent Assistant with LangGraph

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![LangGraph](https://img.shields.io/badge/LangGraph-multi--agent-4f46e5)
![OpenAI](https://img.shields.io/badge/OpenAI-gpt--4o--mini-412991?logo=openai&logoColor=white)
![Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![Tests](https://img.shields.io/badge/tests-51%20passing-2ea44f)

A team of language-model agents, coordinated with **LangGraph**, that answers questions about a small fictional
company (Lumora Robotics). A supervisor routes the work, a researcher retrieves facts, an analyst calculates with
safe tools, a writer drafts the answer, and a reviewer checks every claim against the facts before the answer is
returned.

The project also asks an honest engineering question: **does the extra machinery pay off?** An evaluation script runs
the same 18 questions through the agent team and through a single-call baseline, and reports accuracy, routing,
model calls and time for both.

<!-- Add a screenshot of the app here:  ![App screenshot](docs/app.png) -->

## Highlights

- **Supervisor pattern in LangGraph.** A shared state, conditional edges, and a reviewer loop that allows one rewrite.
- **Code-level guardrails.** The supervisor model proposes the next agent; plain code enforces the rules, so the loop
  always terminates (no agent runs twice, no calculation before facts exist).
- **Grounded answers.** The writer sees only the extracted facts, and the reviewer verifies the draft against them.
  Answers the reviewer cannot confirm are shown as *not verified* instead of being presented as correct.
- **Safe tool use.** The analyst has a calculator built on `ast` (no `eval`) and a date-difference tool.
- **Measured, not assumed.** Built-in evaluation against a single-call baseline with accuracy, routing, calls and time.
- **Tested without an API key.** 51 unit tests run against a fake model.

## Architecture

```mermaid
flowchart LR
    Q([Question]) --> S{Supervisor}
    S -->|needs facts| R[Researcher]
    S -->|needs a calculation| A[Analyst]
    R --> S
    A --> S
    S -->|enough facts| W[Writer]
    W --> V{Reviewer}
    V -->|approved| ANS([Answer])
    V -->|rejected, once| W
```

| Agent | Job | How |
|---|---|---|
| Supervisor | Decides which agent works next | Model choice, then checked by code (`choose_next`) |
| Researcher | Finds the relevant facts | Embeddings search over document paragraphs (top 4), model extracts facts with their source file |
| Analyst | Arithmetic and date maths on the facts found | Calculator and date-difference tools |
| Writer | Drafts the answer from the facts only | With no facts it returns a fixed "not enough information" answer without calling the model |
| Reviewer | Checks every claim against the facts | Approves, or sends the draft back once; a draft rejected twice is returned as unverified |

All agents read and update one shared state: the question, the facts found, which agents have worked, the draft,
the reviewer's feedback and a trace of every step (shown in the app and with `--trace`).

## Results

One run, `gpt-4o-mini`, temperature 0, 18 questions (11 lookups, 3 calculations, 1 multi-document question, 3 the
documents cannot answer).

| | Agent team | Single-call baseline |
|---|---|---|
| Correct answers | 17 / 18 (94%) | 17 / 18 (94%) |
| Chat calls per question | 5.1 | 1.0 |
| Seconds per question | 7.0 | 1.1 |

The agent team's routing was right on 94% of questions (the analyst ran exactly when a calculation was needed) and the
reviewer approved 94% of its answers.

**What the run shows**

- **A tie on accuracy, at about five times the calls and six times the time.** On this small dataset the agent team
  was not more accurate overall.
- **The two systems failed on different questions.** The baseline answered "I do not have enough information" for a
  date difference between two incidents, where the agent team used its date tool and answered 21 days. The agent team
  listed only two of the three teams that report to the CTO, where the baseline listed all three.
- **The reviewer caught the incomplete answer.** It rejected the two-team answer twice, and the app returned it
  marked as unverified instead of presenting it as correct.
- **The supervisor skipped the analyst once.** For a "how many years" question the writer did the subtraction itself.
  The answer was right, but the calculation tool was not used.
- **Open question:** why the third team was missing. `python -m src.evaluate --ids q11` re-runs that question and
  prints the facts the researcher found, which shows whether retrieval or the writer dropped it.

**How to read these numbers**

- A single run on 18 questions written by the project author: one question is 5.6 percentage points, so the accuracy
  tie says little and differences of one or two questions are not meaningful.
- Answers are scored by checking for expected words, which can miss a correct answer worded differently.
- With five short documents, a baseline that sees everything in one prompt is strong. The agent design is expected to
  matter more with larger document sets and tool-heavy questions; this project does not yet test that.

## Quick start

Requires Python 3.10+ and an OpenAI API key.

```bash
python -m venv .venv
.venv\Scripts\activate            # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

Copy `.env.example` to `.env` and add your OpenAI API key. `.env` is git-ignored; never commit it.

## Usage

```bash
python -m src.ask "Who leads the team that runs Fleet Hub?" --trace   # one question, with each agent's steps
streamlit run app.py                                                  # web interface
python -m src.evaluate                  # all 18 questions, both systems (roughly 120 model calls)
python -m src.evaluate --limit 5        # quick check on the first five questions
python -m src.evaluate --ids q11,q14    # re-run chosen questions and show the facts the researcher found
```

The web app shows the answer with a verification badge, the step-by-step agent timeline, the agent graph for that
question, the facts used with their source documents, and the saved evaluation results.

## Project structure

```
app.py                  Streamlit interface
src/config.py           settings from .env
src/llm.py              OpenAI chat wrapper that counts calls per agent
src/docs_index.py       paragraph splitting, embeddings, cosine search, cache
src/tools.py            calculator and date-difference tools
src/agents.py           supervisor, researcher, analyst, writer, reviewer
src/graph.py            LangGraph wiring and run_question()
src/baseline.py         single-call comparison system
src/ask.py              command-line interface
src/evaluate.py         evaluation against the baseline
src/ui_helpers.py       HTML and graph helpers for the app (no Streamlit dependency)
data/docs/              the sample company documents
data/eval_questions.json  the 18 evaluation questions with expected answers
tests/                  pytest unit tests (fake model, no API key needed)
```

## Testing

```bash
pip install -r requirements-dev.txt
python -m pytest
```

## Limitations and next steps

- Retrieval is paragraph-level semantic search only; there is no keyword or graph search.
- The reviewer is a model too, so it can miss errors. It is a check, not a proof.
- The evaluation set should grow and be scored by a second model or by hand, to catch correct answers worded differently.
- Test the agent team against the baseline on a larger document set, where a single prompt can no longer hold everything.
- Add more tools (a database query, a web lookup) following the same pattern as the calculator.

The company, people and incidents in `data/docs/` are fictional and written for this project.
