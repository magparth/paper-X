"""Build the paper's tables (CSV) and figures (PNG at 300 dpi, and PDF) from recorded results.

    python -m pip install matplotlib
    python research/make_figures.py

Exam runs are read from data/exams (not in Git, because it holds answer keys) and saved as
counts only in research/data/exam_attempts.csv. Without data/exams that CSV is reused.
"""

import csv
import json
import math
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

HERE = Path(__file__).parent
DATA, FIGURES, EXAMS = HERE / "data", HERE / "figures", HERE.parent / "data" / "exams"
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]
BLUES = LinearSegmentedColormap.from_list("blues", ["#ffffff", "#cce3fd", "#6aabf1", "#1757ac"])
NAMES = {"qwen3:4b": "Qwen3 4B", "qwen3:8b": "Qwen3 8B", "qwen3.5:4b": "Qwen3.5 4B",
         "qwen3.5:9b": "Qwen3.5 9B", "SparkLLM/Spark-X2.6-4B:q4_k_m": "Spark-X2.6 4B",
         "nanbeige/Nanbeige4.3-3B:q4_k_m": "Nanbeige4.3 3B"}
STAGES = ["Accepted", "Stopped: author's output unusable", "Stopped: code checks",
          "Stopped: solvers", "Stopped: topic check or critic"]
RUNS = ["demo-001", "demo-002", "demo-003", "demo-004", "demo-005"]

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"], "font.size": 9,
    "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": INK,
    "axes.edgecolor": GRID, "axes.spines.top": False, "axes.spines.right": False,
    "axes.spines.left": False, "ytick.left": False, "xtick.bottom": False, "axes.axisbelow": True,
    "pdf.fonttype": 42, "legend.frameon": False,
})


def read_jsonl(path):
    return [json.loads(line) for line in path.open(encoding="utf-8")] if path.exists() else []


def write_csv(name, header, rows):
    with (DATA / name).open("w", newline="", encoding="utf-8") as file:
        csv.writer(file).writerows([header, *rows])


def save(figure, name):
    for kind in ("png", "pdf"):
        figure.savefig(FIGURES / f"{name}.{kind}", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(figure)
    print("figure", name)


def wilson(k, n, z=1.96):
    """95% confidence interval for a proportion; honest for small samples."""
    centre, spread = k / n + z * z / (2 * n), z * math.sqrt(k / n * (1 - k / n) / n + z * z / (4 * n * n))
    return max(0, (centre - spread) / (1 + z * z / n)), min(1, (centre + spread) / (1 + z * z / n))


# ---- exam runs -------------------------------------------------------------------

def stage(attempt):
    if attempt["verdict"]["decision"] == "accept":
        return STAGES[0]
    if not attempt["item"]:
        return STAGES[1]
    if not attempt["solvers"]:
        return STAGES[2]
    return STAGES[3] if any(s["status"] != "agrees" for s in attempt["solvers"]) else STAGES[4]


def exam_attempts():
    path = DATA / "exam_attempts.csv"
    if EXAMS.exists():
        rows = []
        for run in RUNS:
            attempts = read_jsonl(EXAMS / run / "attempts.jsonl")
            if attempts:
                counts = Counter(map(stage, attempts))
                rows.append([run, attempts[-1]["policy_version"], len(attempts),
                             round(sum(a["seconds"] for a in attempts) / 60, 1),
                             *(counts[s] for s in STAGES)])
        write_csv(path.name, ["run", "policy_version", "attempts", "minutes", *STAGES], rows)
    with path.open(encoding="utf-8") as file:
        rows = list(csv.reader(file))[1:]
    labels = [f"{r[0]}  (n = {r[2]})" for r in rows]
    stacked(labels, [[int(v) for v in r[4:]] for r in rows], STAGES, "Attempts", "exam_attempt_outcomes")


def stacked(labels, table, parts, xlabel, name):
    figure, axis = plt.subplots(figsize=(6.6, 0.42 * len(labels) + 1.3))
    left = [0] * len(labels)
    for i, part in enumerate(parts):
        values = [row[i] for row in table]
        if not any(values):
            continue
        axis.barh(labels, values, left=left, height=0.62, color=SERIES[i], label=part,
                  edgecolor="white", linewidth=1.5)
        for y, value in enumerate(values):
            if value:
                axis.text(left[y] + value / 2, y, value, ha="center", va="center",
                          color="white" if i == 0 else INK, fontsize=8)
        left = [a + b for a, b in zip(left, values)]
    axis.invert_yaxis()
    axis.set_xlabel(xlabel)
    axis.xaxis.grid(True, color=GRID, linewidth=0.7)
    axis.legend(loc="lower left", bbox_to_anchor=(0, 1), ncols=3, fontsize=7.5,
                handlelength=1, columnspacing=1.2, borderaxespad=0.2)
    save(figure, name)


# ---- model comparison ------------------------------------------------------------

def authors():
    rows = read_jsonl(DATA / "authors_round2.jsonl")
    groups = {m: [r for r in rows if r["model"] == m] for m in dict.fromkeys(r["model"] for r in rows)}
    topics = list(dict.fromkeys(r["topic"] for r in rows))
    full = 5 * 6  # samples x topics
    groups = {m: g for m, g in groups.items() if len(g) == full}  # finished models only
    if not groups:
        return
    summary = []
    for model, group in groups.items():
        k, n = sum(r["why"] == "PASS" for r in group), len(group)
        low, high = wilson(k, n)
        summary.append([NAMES[model], k, n, round(k / n, 3), round(low, 3), round(high, 3),
                        round(sum(r["seconds"] for r in group) / n, 1)])
    write_csv("author_summary.csv", ["model", "passed", "questions", "pass_rate", "ci95_low",
                                     "ci95_high", "mean_seconds"], summary)
    names = [s[0] for s in summary]

    figure, axis = plt.subplots(figsize=(5.2, 0.5 * len(names) + 0.9))
    rates = [100 * s[3] for s in summary]
    axis.barh(names, rates, height=0.5, color=SERIES[0])
    axis.errorbar(rates, names, xerr=[[r - 100 * s[4] for r, s in zip(rates, summary)],
                                      [100 * s[5] - r for r, s in zip(rates, summary)]],
                  fmt="none", ecolor=INK, elinewidth=1, capsize=3)
    for y, s in enumerate(summary):
        axis.text(100 * s[5] + 2, y, f"{s[1]} of {s[2]}", va="center")
    axis.set_xlim(0, 100)
    axis.invert_yaxis()
    axis.set_xlabel("Questions passing the code checks (%), with 95% interval")
    axis.xaxis.grid(True, color=GRID, linewidth=0.7)
    save(figure, "author_pass_rate")

    figure, axis = plt.subplots(figsize=(5.2, 0.5 * len(names) + 0.9))
    axis.barh(names, [s[6] for s in summary], height=0.5, color=SERIES[0])
    for y, s in enumerate(summary):
        axis.text(s[6], y, f" {s[6]:.0f} s", va="center")
    axis.invert_yaxis()
    axis.set_xlabel("Mean time to write one question (s), including repairs")
    axis.xaxis.grid(True, color=GRID, linewidth=0.7)
    save(figure, "author_time")

    grid = [[sum(r["why"] == "PASS" for r in g if r["topic"] == t) for t in topics] for g in groups.values()]
    size = full // len(topics)
    write_csv("author_by_topic.csv", ["model", *topics], [[n, *g] for n, g in zip(names, grid)])
    figure, axis = plt.subplots(figsize=(6.2, 0.5 * len(names) + 1))
    axis.imshow(grid, cmap=BLUES, vmin=0, vmax=size, aspect="auto")
    for y, line in enumerate(grid):
        for x, value in enumerate(line):
            axis.text(x, y, f"{value}/{size}", ha="center", va="center",
                      color="white" if value > 0.7 * size else INK)
    axis.set_xticks(range(len(topics)), [t.replace(" ", "\n", 1) for t in topics], color=INK, fontsize=8)
    axis.set_yticks(range(len(names)), names)
    axis.set_xticks([x - 0.5 for x in range(1, len(topics))], minor=True)
    axis.set_yticks([y - 0.5 for y in range(1, len(names))], minor=True)
    axis.grid(which="minor", color="white", linewidth=2)
    axis.tick_params(which="both", length=0)
    axis.spines[:].set_visible(False)
    save(figure, "author_by_topic")


def author_review():
    """Verdicts on the questions that passed the code checks, before any solver saw them."""
    with (DATA / "author_review.csv").open(encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    parts = {"sound": "Sound", "wrong key": "Wrong answer key", "flawed question": "Flawed question"}
    models = list(dict.fromkeys(r["model"] for r in rows))
    table = []
    for model in models:
        counts = Counter(r["verdict"] for r in rows if r["model"] == model)
        table.append([*(counts[p] for p in parts), 30 - sum(counts.values())])
    header = [*parts.values(), "Rejected by code checks"]
    write_csv("author_review_summary.csv", ["model", *header],
              [[NAMES[m], *line] for m, line in zip(models, table)])
    stacked([NAMES[m] for m in models], table, header, "Questions written (30 per model)", "author_review")


def solvers():
    rows = read_jsonl(DATA / "solvers.jsonl")
    models = [m for m, n in Counter(r["model"] for r in rows).items() if n == 12]
    if not models:
        return
    parts = ["Correct", "Wrong answer", "No usable answer"]
    table, summary = [], []
    for model in models:
        group = [r for r in rows if r["model"] == model]
        status = Counter(r["status"] for r in group)
        counts = [status["agrees"], status["disagrees"], 12 - status["agrees"] - status["disagrees"]]
        table.append(counts)
        summary.append([NAMES[model], *counts, round(sum(r["seconds"] for r in group) / 12, 1)])
    write_csv("solver_summary.csv", ["model", *parts, "mean_seconds"], summary)
    stacked([s[0] for s in summary], table, parts, "Questions (12 with known answers)", "solver_accuracy")


# ---- architecture ----------------------------------------------------------------

def architecture():
    figure, axis = plt.subplots(figsize=(7.2, 2.8))
    axis.set(xlim=(0, 100), ylim=(5, 44))
    axis.axis("off")
    boxes = [  # x, y, title, detail, is a model
        (2, 27, "Author", "question, formulas,\ntypical mistakes", True),
        (27, 27, "Formula engine", "computes key, options,\nsolution, with units", False),
        (52, 27, "Code checks", "unstated data, ambiguity,\ndifficulty, duplicates", False),
        (77, 27, "Solvers A and B", "see only the\nquestion text", True),
        (77, 6, "Topic check", "not told the\nintended topic", True),
        (52, 6, "Critic", "clarity, realism,\nmissing data", True),
        (27, 6, "Decision gate", "accepts only complete,\nunanimous evidence", False),
        (2, 6, "Exam paper", "issued only when every\nquestion is accepted", False),
    ]
    for x, y, title, detail, model in boxes:
        axis.add_patch(FancyBboxPatch((x, y), 21, 12, boxstyle="round,pad=0,rounding_size=1.2",
                                      facecolor="#cce3fd" if model else "#f1f1f1",
                                      edgecolor="#257de0" if model else "#8a8a8a", linewidth=1))
        axis.text(x + 10.5, y + 9.1, title, ha="center", va="center", weight="bold", fontsize=8.5)
        axis.text(x + 10.5, y + 4.2, detail, ha="center", va="center", fontsize=7, color="#444444")
    arrows = [((23, 33), (27, 33)), ((48, 33), (52, 33)), ((73, 33), (77, 33)), ((87.5, 27), (87.5, 18)),
              ((77, 12), (73, 12)), ((52, 12), (48, 12)), ((27, 12), (23, 12))]
    for start, end in arrows:
        axis.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=9, color=INK,
                                       linewidth=1, shrinkA=0, shrinkB=0))
    axis.add_patch(FancyArrowPatch((37.5, 18), (12.5, 27), arrowstyle="-|>", mutation_scale=9,
                                   color=MUTED, linewidth=1, linestyle=(0, (4, 2)), shrinkA=0, shrinkB=0))
    axis.text(29.5, 23, "not accepted: write a new question", fontsize=7, color=MUTED)
    for x, color, edge, text in ((2, "#cce3fd", "#257de0", "Language model"),
                                 (24, "#f1f1f1", "#8a8a8a", "Deterministic code")):
        axis.add_patch(FancyBboxPatch((x, 41), 2.5, 2, boxstyle="round,pad=0,rounding_size=0.5",
                                      facecolor=color, edgecolor=edge, linewidth=1))
        axis.text(x + 3.5, 42, text, va="center", fontsize=7.5)
    save(figure, "architecture")


if __name__ == "__main__":
    DATA.mkdir(exist_ok=True)
    FIGURES.mkdir(exist_ok=True)
    architecture()
    exam_attempts()
    authors()
    author_review()
    solvers()
