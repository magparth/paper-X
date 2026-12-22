# Autonomous Exam Builder

Builds complete, calculation-based exams with local AI models: it writes the
questions, verifies them, and issues a paper with a separate answer key.

## Setup

Needs Python 3.11+ and [Ollama](https://ollama.com/).

```powershell
ollama pull qwen3:4b
ollama pull qwen3:8b
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Build an exam

Start Ollama (`ollama serve`) if it is not already running, then open the web app:

```powershell
.\.venv\Scripts\python.exe -m app.web
```

Go to http://localhost:8000. For each subject, choose the level, paste the syllabus (one
topic per line), and set how many easy, medium and hard questions you want. The page shows
each question as it is verified, previews the paper, and downloads the question paper and the
answer key as PDF, or every file as a ZIP. Questions verified so far can be downloaded before the
exam is finished; those files are marked INCOMPLETE. The page is reachable only from your own
computer.

The page is already built, so Node.js is not needed to use it. To change it, see
[frontend/README.md](frontend/README.md).

Or use the command line with a configuration file:

```powershell
.\.venv\Scripts\python.exe -m app.main configs/demo_exam.json
```

Expect about 5 minutes per question on a 4 GB GPU. On macOS and Linux, use
`.venv/bin/python` instead.

## How it works

No model ever supplies a final answer. Agents write *solution programs* (stated values
plus formulas) and code executes them with physical units attached.

| Stage | Who | What it does |
|---|---|---|
| Author | model | Writes a question, its solution program, and typical student mistakes |
| Build | code | Computes the key, the wrong options and the worked solution |
| Code checks | code | Units, unstated data, ambiguous areas, too few steps for the difficulty, missing figures, duplicates |
| Solver A and B | two different models | See only the question text and write their own programs |
| Topic check | model | Names the topic without being told the intended one |
| Critic | model | Looks for ambiguity, missing data, contradictions, off-topic content |
| Gate | code | Accepts only complete, unanimous evidence |

A rejected question is replaced by a new one. If any question cannot be verified, **no
paper is issued**; rerun the same command to continue where it stopped. Before issuing,
every key and verdict is recomputed from the stored record.

Output in `data/exams/<exam_id>/` (ignored by Git):

- `paper.html`: for candidates. Print it, or save it as PDF, from any browser.
- `CONFIDENTIAL_solutions.html` and `CONFIDENTIAL_key.json`
- `INCOMPLETE_paper.html` and `CONFIDENTIAL_INCOMPLETE_solutions.html`: the verified questions
  of an unfinished exam, updated after each one and replaced by the paper once it is complete
- `CONFIDENTIAL_results.html`: every attempt, including rejected ones, and why
- `attempts.jsonl`: the same with all raw evidence
- `report.json` and `sha256.json`

**Scope:** mathematics, physics and (experimental) chemistry questions whose answer is a computable number, as MCQ or
numerical entry. Purely conceptual questions are excluded because code cannot check them.

## Status: research prototype

Have a subject expert review every paper. In early local runs, 12 accepted questions were
checked by hand: all 12 keys were correct, but 2 questions had other flaws (one off topic,
one ambiguous). That sample is far too small to state an accuracy. Known gaps:

- Difficulty is checked only as a minimum number of linked calculations (easy 1, medium 2,
  hard 3). That rules out trivial questions but does not prove a question is hard.
- Student level is requested from the author model but not verified.
- The default author model often writes questions too simple for "medium". In the last two
  medium-only test exams, 5 of 6 and 3 of 6 questions were filled, so no paper was issued.
- Both solvers come from the same model family, so they can share mistakes.

Agreement between independent solutions is strong evidence, not proof. Measure
the error rate with `python -m experiments.fault_benchmark` whenever models or prompts
change.

## Code map

| File | Purpose |
|---|---|
| `frontend/` | Web page source (React, TypeScript) |
| `app/web/` | Web server; serves the built page from `app/web/static/` |
| `app/main.py` | Command line |
| `app/exam/pipeline.py` | Runs the agents, retries, resumes, issues the paper |
| `app/exam/agents.py` | Prompts for the author, solvers, topic check and critic |
| `app/exam/calc.py` | Executes solution programs safely, with units |
| `app/exam/checks.py` | Code checks, answer options, and the accept/reject rule |
| `app/exam/render.py` | Paper, solutions and results pages |
| `app/exam/models.py` | Data structures |
| `app/llm/client.py` | Ollama client |
| `configs/demo_exam.json` | Example exam |

Tests: `.\.venv\Scripts\python.exe -m pytest`

## License

[MIT](LICENSE)
