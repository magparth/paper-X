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

Open the web app:

```powershell
.\.venv\Scripts\python.exe -m app.web
```

It starts Ollama if it is not already running, and stops it again on Ctrl+C (only if the
page started it). Use `--no-ollama` to manage Ollama yourself.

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
| Planner | model | Once per topic, lists different question ideas (situation, quantity asked, method) from the syllabus |
| Author | model | Writes a question to one idea, its solution program, and typical student mistakes |
| Build | code | Computes the key, the wrong options and the worked solution |
| Code checks | code | Units, unstated data, ambiguous areas, a square root whose negative value gives a second answer (mathematics), too few steps for the difficulty, missing figures, duplicates of earlier questions, of the prompt's examples and of the question's own rejected drafts |
| Solver A and B | two different models | See only the question text and write their own programs |
| Topic check | model | Names the topic without being told the intended one |
| Critic | model | Looks for ambiguity, missing data, contradictions, off-topic content |
| Gate | code | Accepts only complete, unanimous evidence |

Questions differ within and across exams because nothing about them is fixed in advance.
For each topic, the planner reads the user's own syllabus line (for example "Quantum physics:
photoelectric effect, de Broglie wavelength") and lists 6 to 12 different ideas. These are
saved in `plan.json`. Questions on the same topic each start from a different idea, retries
move on to further ideas, and each attempt is also given a shape such as "work backwards" or
"two stages". The author sees its own rejected drafts so it does not repeat them. Each exam
has a random seed, stored in its `config.json`, so a run can be repeated exactly. Any topic
works, but only within physics, mathematics and chemistry, and only for questions with a
numerical answer. The first 4 attempts at a question follow planned ideas; later attempts
alternate between the author's own choice (so an idea it cannot write does not block the
question) and the next planned idea (left alone, the small author repeats one question).

Standard constants (physics: h, c, m_e, q_e, G; chemistry: N_A, R) may be used by name. When a
solution uses one without stating it, its value is printed in the question, so the question
still states every value it needs. A constant the user enters always takes precedence.

Units are read as textbooks write them (km/h or kmph, s-1, Torr, J/g°C). A value stated in
another unit still counts as stated: "6400 km" states 6.4e6 m, and "25 °C" states 298.15 K.
The unit must match as well as the number: "10 kg" does not state g = 10 m/s^2, so g is then
printed in the question.
A bare °C is refused, because it could be a temperature or a change; the error tells the model
to use K. A concentration enters a logarithm in mol/L (pH = -log10(c)), and a plain "log" is
refused as ambiguous: ln or log10 must be written.

`root(f, n, lo, hi)` searches whole numbers when f uses comb, perm or factorial, so "the
coefficient of x^3 in (1 + x)^n is 10; find n" is written `root(comb(n, 3) - 10, n, 0, 50)`.
If no whole n fits, the question is refused as inconsistent.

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

Have a subject expert review every paper. In local runs, 28 accepted questions were checked
by hand (by the developer, not an independent expert): all 28 keys were correct, but 3
questions had other flaws (one off topic, two ambiguous). That sample is far too small to
state an accuracy. Known gaps:

- Difficulty is checked only as a minimum number of linked calculations. The author is asked
  for easy 1, medium 2, hard 3, and a draft is accepted with easy 1, medium 2, hard 2. A step
  counts if it combines quantities or applies a function to one (ln(2) / t_half counts;
  merely rescaling or squaring one quantity does not). That rules out trivial questions but
  does not prove a question is hard.
- Student level is requested from the author model but not verified.
- The default author model often writes questions too simple for "medium", or programs it
  cannot run. The last 3 physics + 3 mathematics medium test filled 5 of 6 in 31 minutes
  (definite integrals stayed empty: a two-step integral question usually needs solving an
  equation, which the author model rarely programs correctly).
- Topics far from common textbook problems are much harder for the small author model. A
  quantum physics test (photoelectric effect, de Broglie wavelength, hydrogen energy levels)
  accepted nothing in 12 attempts: nearly every program had unit or formula errors. The
  checks rejected them all, so nothing wrong was printed, but no paper was issued either.
- The smaller solver (qwen3:4b) also rejects correct questions: in one test, 3 of 7 rejected
  Newton's-laws questions had a correct key. This costs time, not accuracy.
- A second valid answer is caught by code only when it comes from a square root in a
  mathematics question (a common ratio of +2√2 or -2√2 when only r^2 = 8 is fixed). Other
  cases, such as two roots of an equation the question sets up, rely on the critic.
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
| `app/exam/agents.py` | Prompts for the planner, author, solvers, topic check and critic |
| `app/exam/variety.py` | Gives each attempt one planned idea and a question shape |
| `app/exam/calc.py` | Executes solution programs safely, with units |
| `app/exam/checks.py` | Code checks, answer options, and the accept/reject rule |
| `app/exam/render.py` | Paper, solutions and results pages |
| `app/exam/models.py` | Data structures |
| `app/llm/client.py` | Ollama client |
| `configs/demo_exam.json` | Example exam |

Tests: `.\.venv\Scripts\python.exe -m pytest`

## License

[MIT](LICENSE)
