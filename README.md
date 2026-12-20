# Autonomous Exam Builder

Builds a complete mathematics and physics exam with local AI models: it writes the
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

Turns an exam configuration into a finished paper with no human step:

```powershell
ollama serve                                   # if Ollama is not already running
.\.venv\Scripts\python.exe -m app.main configs/demo_exam.json
```

No model ever supplies a final answer. Agents write *solution programs* (stated values
plus formulas) and code executes them with physical units attached.

| Stage | Who | What it does |
|---|---|---|
| Author | model | Writes a question, its solution program, and typical student mistakes |
| Build | code | Computes the key, the wrong options and the worked solution |
| Code checks | code | Units, unstated data, missing figures, embedded options, duplicates |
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
- `CONFIDENTIAL_results.html`: every attempt, including rejected ones, and why
- `attempts.jsonl`: the same with all raw evidence
- `report.json` and `sha256.json`

**Scope:** mathematics and physics questions whose answer is a computable number, as MCQ or
numerical entry. Purely conceptual questions are excluded because code cannot check them.

**Limits:** agreement between independent solutions is strong evidence, not proof. Measure
the error rate with `python -m experiments.fault_benchmark` whenever models or prompts
change.

## Code map

| File | Purpose |
|---|---|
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
