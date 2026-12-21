# Results for the paper

`figures/` holds each figure as PNG (300 dpi) and PDF (use the PDF in LaTeX). `data/` holds the
numbers behind them. Rebuild with `python -m pip install matplotlib`, then
`python research/make_figures.py`.

## Figures and suggested captions

| File | Suggested caption |
|---|---|
| `architecture` | System overview. Language models propose questions and solutions; deterministic code computes every answer and decides. A candidate that fails at any stage is replaced. |
| `exam_attempt_outcomes` | Outcome of every candidate question in five development runs. Each bar shows the first stage that stopped a candidate. |
| `author_pass_rate` | Share of generated questions that pass the code checks, by author model (30 questions each; 95% Wilson intervals). |
| `author_review` | Quality of the 30 questions written by each author model, before any solver sees them. Verdicts are from a manual review of every question that passed the code checks. |
| `author_by_topic` | Questions passing the code checks, by author model and topic (5 per cell). |
| `author_time` | Mean time to write one question, including up to two repairs, on an RTX 3050 Ti laptop GPU (4 GB). |
| `solver_accuracy` | Solver answers to 12 hand-written questions with known answers. |

## Read this before citing a number

- **Passing the code checks does not mean a question is correct.** Of 43 author-comparison
  questions that passed, 29 were sound. No solver or critic had judged them at that point.
- **The review in `data/author_review.csv` was done by an AI assistant (Claude), not an
  independent expert.** Have a subject expert confirm it before publishing.
- **The five runs are not a controlled comparison.** The rules, prompts and code changed between
  them (see `policy_version` in `data/exam_attempts.csv`), so do not present them as a trend. `demo-002` was stopped early,
  and the prompt also changed during `demo-004`.
- **Samples are small:** 30 questions per author and 12 per solver. Overlapping intervals mean the
  models cannot be separated.
- **The 12 solver questions are easy** and were also used during development.
- Models ran with thinking disabled. Published benchmark scores usually have it enabled.
- `data/authors_round1.jsonl` used a prompt that did not explain the `stem` field. Spark-X2.6
  scored 0 of 30 largely for that reason, and Nanbeige4.3 was stopped after 21 questions because
  it was too slow on this hardware. It is kept for transparency and is not plotted.
