# Multi-Agent Assistant (LangGraph)

A team of language-model agents, coordinated with **LangGraph**, that answers questions about a small fictional
company (Lumora Robotics). A **supervisor** decides who works next. A **researcher** finds facts in the documents,
an **analyst** does arithmetic and date calculations with safe tools, a **writer** drafts the answer from the facts,
and a **reviewer** checks every claim against those facts and sends the draft back if something is unsupported.

The project also measures whether the extra machinery helps: an evaluation script runs the same questions through
the agent team and through a **single-call baseline** (one model call with every document in the prompt) and
reports accuracy, routing, calls and time for both.

## How it works

```
question
   |
   v
supervisor  <-----------------+
   | chooses                   |
   +--> researcher (search documents, extract facts) --+
   +--> analyst    (calculator / date tool) -----------+
   |
   +--> writer --> reviewer --+--> approved --> answer
          ^                   |
          +---- rejected -----+   (one rewrite at most)
```

- **State.** All agents read and update one shared state: the question, the facts found, which agents already
  worked, the draft answer, the reviewer's feedback and a trace of every step.
- **Supervisor pattern.** The supervisor model picks the next agent, but plain code enforces the rules: no agent
  runs twice, the analyst never runs before facts exist, and the loop always ends at the writer.
- **Grounding.** The writer only sees the extracted facts. With no facts it returns a fixed
  "I do not have enough information" answer without calling the model. The reviewer then checks the draft against
  the facts, and a draft that fails twice is returned marked as unverified.
- **Tools.** The analyst can only run a calculator (parsed with `ast`, no `eval`) and a date-difference tool.
- **Retrieval.** Documents are split into paragraphs and embedded with OpenAI embeddings; the researcher gets the
  four closest paragraphs. Embeddings are cached in `data/index_cache.json` until a document changes.

## Setup

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Copy `.env.example` to `.env` and add your OpenAI API key. Never commit `.env`.

## Run it

```
python -m src.ask "Who leads the team that runs Fleet Hub?" --trace
python -m src.evaluate               # all questions, both systems (roughly 120 model calls)
python -m src.evaluate --limit 5     # a quick check on the first five questions
python -m src.evaluate --ids q11,q14 # re-run chosen questions and show the facts the researcher found
streamlit run app.py                 # web interface with the agent trace and agent graph
```

## Evaluation

`data/eval_questions.json` holds 18 questions: 11 that need lookups, 3 that need a calculation (a year count, a
date difference), 1 that needs several documents combined, and 3 that the documents cannot answer, where the right
behaviour is to say so. Each question lists the words a correct answer must contain.

`python -m src.evaluate` reports:

| Measure | Meaning |
|---|---|
| Accuracy | Answers containing every expected item, for the agent team and for the baseline |
| Routing | The analyst ran exactly when the question needs a calculation |
| Verified | The reviewer approved the answer |
| Calls and seconds | Average chat-model calls and time per question |

**Results** (one run, `gpt-4o-mini`, 18 questions):

| | Agent team | Single-call baseline |
|---|---|---|
| Correct answers | 17 / 18 (94%) | 17 / 18 (94%) |
| Chat calls per question | 5.1 | 1.0 |
| Seconds per question | 7.0 | 1.1 |

The agent team's routing was right on 94% of questions (the analyst ran exactly when a calculation was needed), and
the reviewer approved 94% of its answers.

What the run shows:
- **A tie on accuracy, at about five times the calls and six times the time.** On this small dataset the agent team
  was not more accurate overall.
- **They failed on different questions.** The baseline said "I do not have enough information" for the date
  difference between the two incidents, where the agent team used its date tool and answered 21 days. The agent team
  listed only two of the three teams that report to the CTO, where the baseline listed all three.
- **The reviewer caught the incomplete answer.** The two-team answer was rejected twice and returned marked as
  unverified rather than presented as correct. That case is the one non-verified answer.
- **The supervisor skipped the analyst once.** For "How many years had Karthik Iyer been at Lumora by 2026?" the
  writer did the subtraction itself. The answer (4 years) was right, but the calculation tool was not used.
- **Not yet diagnosed:** why the Navigation team was missing from the agent answer. The saved results now include the
  facts the researcher found, so a re-run of that question (`python -m src.evaluate --ids q11`) shows whether the
  researcher missed the fact or the writer dropped it.

How to read the results honestly:
- This is a single run at temperature 0 with one model; a one-question difference is 5.6 percentage points, so the
  accuracy tie says little. The question set is small (18) and was written by the project author from five short documents, so differences of
  one or two questions are not meaningful.
- Answers are scored by looking for expected words, which can miss a correct answer worded differently.
- With documents this short, a one-call baseline that sees everything is strong. The agent team costs more calls and
  time. In this run its clear advantage was the calculation that needs a tool; both systems correctly refused the three
  questions the documents cannot answer.

## Limitations and future work

- Retrieval is paragraph-level semantic search only; there is no graph or keyword search.
- The reviewer is a model too, so it can miss errors. It is a check, not a proof.
- The evaluation set should grow, and answers could be scored by a second model or by hand for wording differences.
- The analyst supports two tools; more tools (a database query, a web lookup) would follow the same pattern.

## Project structure

```
app.py                  Streamlit interface
src/config.py           settings from .env
src/llm.py              OpenAI chat wrapper that counts calls per agent
src/docs_index.py       paragraphs, embeddings, cosine search, cache
src/tools.py            calculator and date-difference tools
src/agents.py           supervisor, researcher, analyst, writer, reviewer
src/graph.py            LangGraph wiring and run_question()
src/baseline.py         single-call comparison system
src/ask.py              command-line question
src/evaluate.py         evaluation against the baseline
src/ui_helpers.py       agent graph picture and trace cards
data/docs/              the sample documents
data/eval_questions.json
tests/                  pytest unit tests (fake model, no API key needed)
```

## Tests

```
pip install -r requirements-dev.txt
python -m pytest
```
