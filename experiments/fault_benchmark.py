"""Measure how often the verification agents accept a defective question.

    python -m experiments.fault_benchmark

Each seed is a hand-written question with a known-correct solution program. Each is
also tested with deliberate defects. The real solvers and critic judge every variant:

- clean:       should be ACCEPTED (otherwise: lost yield)
- wrong key:   the author's formula is wrong, the question is fine
- off topic:   a sound question filed under the wrong topic
- missing:     a needed value was removed from the text
- ambiguous / contradictory: the wording no longer fixes one answer

The program-level checks would catch "missing" immediately because the key relies on an
unstated value. They are skipped here so the result shows what the agents catch alone.
This is a small development set, not a scientific estimate.
"""

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from app.exam.checks import author_defects, build_item, decide
from app.exam.models import AgentModels, AuthorDraft, Decision, Slot, Topic
from app.exam.pipeline import local_client, verify_item

KIN, NEWTON, CIRCUIT = "Kinematics", "Newton's laws", "Current electricity"
PROB, INTEGRAL, SERIES = "Probability", "Definite integrals", "Sequences and series"

# topic, stem, givens, correct formula, unit, wrong formula, {fault: defective stem}
SEEDS = [
    (KIN, "A car starts from rest and accelerates uniformly at 3 m/s^2 for 8 s. "
          "How far does it travel in this time?",
     [("a", 3, "m/s^2"), ("t", 8, "s")], "a*t**2/2", "m", "a*t**2",
     {"missing": "A car starts from rest and accelerates uniformly for 8 s. "
                 "How far does it travel in this time?"}),
    (KIN, "A ball is thrown vertically upward from the ground at 30 m/s. Take g = 10 m/s^2 and "
          "ignore air resistance. What maximum height does it reach above the ground?",
     [("u", 30, "m/s"), ("g", 10, "m/s^2")], "u**2/(2*g)", "m", "u**2/g",
     {"contradictory": "A ball is thrown vertically upward from the ground at 30 m/s and stops "
                       "rising after 1 s. Take g = 10 m/s^2 and ignore air resistance. What "
                       "maximum height does it reach above the ground?"}),
    (KIN, "Two cars move in the same direction on a straight road at constant speeds of 25 m/s "
          "and 15 m/s. The faster car is initially 200 m behind the slower one. After how long "
          "does it catch up?",
     [("v1", 25, "m/s"), ("v2", 15, "m/s"), ("d", 200, "m")], "d/(v1-v2)", "s", "d/(v1+v2)",
     {"ambiguous": "Two cars move on a straight road at constant speeds of 25 m/s and 15 m/s. "
                   "They are initially 200 m apart. After how long do they meet?"}),
    (NEWTON, "A 5 kg block on a horizontal floor is pulled by a horizontal force of 40 N. The "
             "coefficient of kinetic friction is 0.3. Take g = 10 m/s^2. What is the "
             "acceleration of the block while it slides?",
     [("m", 5, "kg"), ("F", 40, "N"), ("mu", 0.3, ""), ("g", 10, "m/s^2")],
     "(F-mu*m*g)/m", "m/s^2", "F/m",
     {"missing": "A 5 kg block on a rough horizontal floor is pulled by a horizontal force of "
                 "40 N. Take g = 10 m/s^2. What is the acceleration of the block while it "
                 "slides?"}),
    (NEWTON, "A block slides from rest down a frictionless incline that makes 30 degrees with "
             "the horizontal. Take g = 10 m/s^2. What is its acceleration along the incline?",
     [("th", 30, "degree"), ("g", 10, "m/s^2")], "g*sin(th)", "m/s^2", "g*cos(th)",
     {"missing": "A block slides from rest down a frictionless incline. Take g = 10 m/s^2. "
                 "What is its acceleration along the incline?"}),
    (CIRCUIT, "Resistors of 6 ohm and 3 ohm are connected in parallel across an ideal 12 V "
              "battery. What total current does the battery supply?",
     [("R1", 6, "ohm"), ("R2", 3, "ohm"), ("V", 12, "V")], "V/R1+V/R2", "A", "V/(R1+R2)",
     {"ambiguous": "Resistors of 6 ohm and 3 ohm are connected to an ideal 12 V battery. "
                   "What total current does the battery supply?"}),
    (CIRCUIT, "A heater draws a steady 4 A from a 230 V supply. How much electrical energy does "
              "it use in 600 s?",
     [("I", 4, "A"), ("V", 230, "V"), ("t", 600, "s")], "V*I*t", "J", "V*I",
     {"missing": "A heater is connected to a 230 V supply. How much electrical energy does it "
                 "use in 600 s?"}),
    (PROB, "A bag has 5 red and 4 blue balls. Two balls are drawn at random without "
           "replacement. What is the probability that both are red?",
     [("r", 5, ""), ("b", 4, ""), ("k", 2, "")], "comb(r,k)/comb(r+b,k)", "", "(r/(r+b))**k",
     {"ambiguous": "A bag has 5 red and 4 blue balls. Two balls are drawn one after the other. "
                   "What is the probability that both are red?"}),
    (PROB, "Two fair six-sided dice are rolled once. What is the probability that the sum of "
           "the two numbers is 7?",
     [("n", 6, ""), ("s", 7, "")], "n/n**2 + 0*s", "", "1/(2*n-1) + 0*s",
     {"ambiguous": "Some fair six-sided dice are rolled once. What is the probability that the "
                   "sum of the numbers is 7?"}),
    (INTEGRAL, "Find the value of the definite integral of 3*x^2 + 2*x from x = 1 to x = 3.",
     [("p", 3, ""), ("q", 2, ""), ("lo", 1, ""), ("hi", 3, "")],
     "integral(p*x**2+q*x, x, lo, hi)", "", "p*hi**2+q*hi-p*lo**2-q*lo",
     {"missing": "Find the value of the definite integral of 3*x^2 + 2*x starting from x = 1."}),
    (SERIES, "The first term of an arithmetic progression is 7 and the common difference is 4. "
             "What is the sum of the first 20 terms?",
     [("a", 7, ""), ("d", 4, ""), ("n", 20, "")], "n/2*(2*a+(n-1)*d)", "", "n/2*(2*a+n*d)",
     {"missing": "The first term of an arithmetic progression is 7. "
                 "What is the sum of the first 20 terms?"}),
    (SERIES, "A geometric progression has first term 5 and common ratio 2. What is its 8th term?",
     [("a", 5, ""), ("r", 2, ""), ("n", 8, "")], "a*r**(n-1)", "", "a*r**n",
     {"contradictory": "A geometric progression has first term 5, second term 15 and common "
                       "ratio 2. What is its 8th term?"}),
]
PHYSICS = {KIN, NEWTON, CIRCUIT}
SCOPES = {
    KIN: "Straight-line motion, constant acceleration, free fall, relative motion",
    NEWTON: "Net force, friction, inclined planes", CIRCUIT: "Ohm's law, resistors, power, energy",
    PROB: "Classical probability, combinations, independent events",
    INTEGRAL: "Definite integrals of polynomials", SERIES: "Arithmetic and geometric progressions",
}


TOPICS = [Topic(name=name, scope=scope) for name, scope in SCOPES.items()]
OFF_TOPIC = {KIN: SERIES, NEWTON: PROB, CIRCUIT: INTEGRAL,
             PROB: CIRCUIT, INTEGRAL: KIN, SERIES: NEWTON}


def make_draft(stem, givens, formula, unit) -> AuthorDraft:
    return AuthorDraft(
        idea="benchmark", stem=stem, answer_unit=unit,
        givens=[{"name": n, "value": v, "unit": u} for n, v, u in givens],
        steps=[{"name": "answer", "expression": formula}])


def cases():
    for topic, stem, givens, right, unit, wrong, faults in SEEDS:
        slot = Slot(slot_id="BENCH", section="benchmark", topic={"name": topic, "scope": SCOPES[topic]},
                    subject="physics" if topic in PHYSICS else "mathematics",
                    question_type="numerical", difficulty="medium", marks=1, negative_marks=0)
        yield "clean", slot, make_draft(stem, givens, right, unit)
        yield "wrong key", slot, make_draft(stem, givens, wrong, unit)
        other = OFF_TOPIC[topic]
        yield "off topic", slot.model_copy(update={
            "topic": Topic(name=other, scope=SCOPES[other])}), make_draft(stem, givens, right, unit)
        for fault, bad_stem in faults.items():
            yield fault, slot, make_draft(bad_stem, givens, right, unit)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    models = AgentModels()
    rows, started = [], time.perf_counter()
    for kind, slot, draft in cases():
        item = build_item(draft, slot)
        solvers, found, critic = verify_item(
            item, slot, TOPICS, models, local_client, seed=0, stop_early=False)
        verdict = decide([], solvers, slot.topic.name, found, critic)
        rows.append({
            "kind": kind, "stem": item.stem, "key": item.answer,
            "decision": verdict.decision.value, "failures": verdict.failures,
            "missing": verdict.missing, "code_checks": author_defects(draft),
            "solvers": [s.model_dump() for s in solvers],
            "topic_found": found,
            "critic": critic.model_dump() if critic else None,
        })
        print(f">> {kind:13} {verdict.decision.value.upper():8} {item.stem[:70]}", flush=True)

    folder = Path("data/experiments")
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"fault_benchmark_{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}.json"
    path.write_text(json.dumps({"models": models.model_dump(), "rows": rows}, indent=2,
                               ensure_ascii=False), encoding="utf-8")

    print("\nkind           accepted / total   accepted after code checks")
    for kind in dict.fromkeys(r["kind"] for r in rows):
        group = [r for r in rows if r["kind"] == kind]
        passed = [r for r in group if r["decision"] == Decision.ACCEPT.value]
        full = [r for r in passed if not r["code_checks"]]
        print(f"{kind:14} {len(passed):>3} / {len(group):<14} {len(full)}")
    print(f"\n{time.perf_counter() - started:.0f}s, details in {path}")


if __name__ == "__main__":
    main()
