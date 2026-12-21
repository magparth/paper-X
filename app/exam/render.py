"""Write the candidate paper and, separately, the confidential key and solutions."""

import hashlib
import html
import json
import re
from pathlib import Path

from app.exam.models import Attempt, ExamConfig, Item, Slot

_CSS = """
body { font-family: sans-serif; font-size: 10.5pt; line-height: 1.4; }
h1 { font-size: 17pt; text-align: center; margin-bottom: 2pt; }
h2 { font-size: 13pt; margin-top: 16pt; border-bottom: 1px solid #000; }
.facts { text-align: center; }
.question { margin-top: 10pt; }
.option { margin-left: 18pt; }
.accept { color: #176b2c; } .reject { color: #a61b1b; } .abstain { color: #8a5a00; }
.small { font-size: 9pt; color: #444; }
.question, .option { break-inside: avoid; break-after: auto; margin-bottom: 2pt; }
.option { margin-top: 2pt; }
@page { size: A4; margin: 18mm; }
@media screen { body { max-width: 180mm; margin: 12mm auto; padding: 0 4mm; } }
"""


def _text(value: str) -> str:
    """Escape, then typeset exponents such as x^2, x**2 and 10^-3."""
    escaped = html.escape(value)
    return re.sub(r"(?:\^|\*\*)\{?(-?\d+)\}?", r"<sup>\1</sup>", escaped)


def _number(value: float) -> str:
    return f"{value:g}"


def _page(title: str, body: list[str]) -> str:
    return (f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>{html.escape(title)}"
            f"</title><style>{_CSS}</style></head><body>{''.join(body)}</body></html>")


def _sections(questions: list[tuple[Slot, Item]]):
    """Yield (question number, slot, item, is first of its section)."""
    previous = None
    for number, (slot, item) in enumerate(questions, start=1):
        section = slot.slot_id.split("-")[0]
        yield number, slot, item, section != previous
        previous = section


def paper_html(config: ExamConfig, questions: list[tuple[Slot, Item]]) -> str:
    total = sum(slot.marks for slot, _ in questions)
    body = [f"<h1>{html.escape(config.title)}</h1>",
            f"<p class='facts'>Time: {config.duration_minutes} minutes &nbsp; | &nbsp; "
            f"Maximum marks: {_number(total)} &nbsp; | &nbsp; Questions: {len(questions)}</p>"]
    if config.instructions:
        body.append("<ol>" + "".join(f"<li>{_text(i)}</li>" for i in config.instructions) + "</ol>")
    for number, slot, item, first in _sections(questions):
        if first:
            kind = "Choose one option." if item.options else "Write the numerical answer."
            body.append(f"<h2>{html.escape(slot.section)}</h2><p class='small'>{kind} "
                        f"Correct: +{_number(slot.marks)}. Wrong: "
                        f"{_number(-slot.negative_marks) if slot.negative_marks else '0'}.</p>")
        body.append(f"<p class='question'><b>{number}.</b> {_text(item.stem)}</p>")
        body += [f"<p class='option'>({'ABCD'[i]}) {_text(option)}</p>"
                 for i, option in enumerate(item.options)]
        if not item.options:
            body.append("<p class='option'>Answer: ____________________</p>")
    return _page(config.title, body)


def key_rows(questions: list[tuple[Slot, Item]]) -> list[dict]:
    return [{
        "question": number,
        "slot_id": slot.slot_id,
        "topic": slot.topic.name,
        "correct_option": "ABCD"[item.correct_option - 1] if item.correct_option else None,
        "answer": item.answer,
        "marks": slot.marks,
        "negative_marks": slot.negative_marks,
    } for number, (slot, item) in enumerate(questions, start=1)]


def solutions_html(config: ExamConfig, questions: list[tuple[Slot, Item]]) -> str:
    title = f"{config.title}: answer key and solutions"
    body = [f"<h1>{html.escape(title)}</h1>", "<p class='facts'><b>CONFIDENTIAL</b></p>"]
    for row, (_, item) in zip(key_rows(questions), questions):
        option = f"({row['correct_option']}) " if row["correct_option"] else ""
        body.append(f"<p class='question'><b>{row['question']}. {option}{_text(item.answer)}</b> "
                    f"<span class='small'>{html.escape(row['topic'])}</span></p>")
        body += [f"<p class='option small'>{_text(line)}</p>" for line in item.solution]
    return _page(title, body)


def results_html(config: ExamConfig, slots: list[Slot], attempts: list[Attempt]) -> str:
    """Every attempt, accepted or not, with the evidence behind the decision."""
    title = f"{config.title}: all results"
    accepted = {a.slot_id for a in attempts if a.verdict.decision.value == "accept"}
    body = [f"<h1>{html.escape(title)}</h1>",
            f"<p class='facts'><b>CONFIDENTIAL</b>: contains answers<br>{len(accepted)} of "
            f"{len(slots)} questions accepted in {len(attempts)} attempts, "
            f"{sum(a.seconds for a in attempts) / 60:.0f} minutes</p>"]
    for slot in slots:
        state = "" if slot.slot_id in accepted else " (not filled)"
        body.append(f"<h2>{slot.slot_id} {html.escape(slot.topic.name)}{state}</h2>")
        for attempt in (a for a in attempts if a.slot_id == slot.slot_id):
            decision = attempt.verdict.decision.value
            item, draft = attempt.item, attempt.draft
            stem = item.stem if item else draft.stem if draft else "No question was produced."
            body.append(f"<p class='question'><b class='{decision}'>{decision.upper()}</b> "
                        f"<span class='small'>attempt {attempt.number}, {attempt.seconds:.0f} s"
                        f"</span><br>{_text(stem)}</p>")
            lines = []
            if item:
                lines += [f"({'ABCD'[i]}) {o}" for i, o in enumerate(item.options)]
                key = f"({'ABCD'[item.correct_option - 1]}) " if item.correct_option else ""
                lines.append(f"Key: {key}{item.answer}")
            lines += [f"{e.solver} ({e.model}): {e.status}, {e.detail}" for e in attempt.solvers]
            if attempt.topic_found:
                lines.append(f"Topic found: {attempt.topic_found}")
            lines += [f"Reason: {r}" for r in attempt.verdict.failures + attempt.verdict.missing]
            body += [f"<p class='option small'>{_text(line)}</p>" for line in lines]
    return _page(title, body)


def write_results(folder: Path, config: ExamConfig, slots: list[Slot],
                  attempts: list[Attempt]) -> None:
    (folder / "CONFIDENTIAL_results.html").write_text(
        results_html(config, slots, attempts), encoding="utf-8")


PARTIAL_FILES = ("INCOMPLETE_paper.html", "CONFIDENTIAL_INCOMPLETE_solutions.html")


def write_partial(folder: Path, config: ExamConfig, slots: list[Slot],
                  accepted: dict[str, Attempt]) -> None:
    """Save the verified questions of an unfinished exam, marked so it cannot pass for a paper."""
    questions = [(slot, accepted[slot.slot_id].item) for slot in slots if slot.slot_id in accepted]
    marked = config.model_copy(update={
        "title": f"INCOMPLETE, NOT FOR USE ({len(questions)} of {len(slots)} questions): "
                 f"{config.title}"})
    for name, page in zip(PARTIAL_FILES, (paper_html, solutions_html)):
        (folder / name).write_text(page(marked, questions), encoding="utf-8")


def write_exam(folder: Path, config: ExamConfig, questions: list[tuple[Slot, Item]]) -> None:
    paper, solutions = paper_html(config, questions), solutions_html(config, questions)
    files = {
        "paper.html": paper.encode("utf-8"),
        "CONFIDENTIAL_solutions.html": solutions.encode("utf-8"),
        "CONFIDENTIAL_key.json": json.dumps(
            key_rows(questions), indent=2, ensure_ascii=False).encode("utf-8"),
    }
    for name, content in files.items():
        (folder / name).write_bytes(content)
    # Lets anyone detect a file that was altered after issue.
    (folder / "sha256.json").write_text(json.dumps(
        {name: hashlib.sha256(content).hexdigest() for name, content in files.items()},
        indent=2), encoding="utf-8")
    for name in PARTIAL_FILES:  # replaced by the finished paper
        (folder / name).unlink(missing_ok=True)
