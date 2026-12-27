"""The LLM agents. Each has one job and sees only what that job needs."""

import random

from app.exam.models import (
    AuthorDraft,
    Brief,
    CriticReport,
    Slot,
    SolverDraft,
    Topic,
    TopicPlan,
    TopicReport,
)

PROGRAM_RULES = """
HOW TO WRITE THE SOLUTION PROGRAM
A computer executes it, so never calculate results yourself.
- givens: each number stated in the question, with a short name, value and unit.
  Units look like: m, s, m/s, m/s^2, kg, N, J, W, V, A, ohm, degree, K, mol, L, mol/L, atm,
  Pa, kJ/mol, J/(g*K), eV, km/h. Use "" for pure numbers.
- Temperatures in K, never °C: 25 °C is 298.15 K; a change of 10 °C is a change of 10 K.
- Concentrations in mol/L. Give Ka and Kb in mol/L and Kw in mol^2/L^2; pH = -log10(c).
- steps: formulas in order, each with a new name and an expression. The LAST step is the answer.
- An expression uses only numbers, given names, and names of earlier steps. Every symbol must
  be defined first: never use the unknown itself. Rearrange the formula to isolate it.
- Give every step a different name. Refer to givens by name instead of retyping their values.
- Write multiplication with *, powers with **.
- Angles with unit degree go straight into sin, cos and tan: write sin(theta).
- Do not round.
- Units are tracked automatically. Never add conversion factors such as 1000/3600.
- Functions: sqrt, sin, cos, tan, asin, acos, atan, exp, ln (natural log), log10, abs, factorial, comb(n,k),
  perm(n,k), derivative(f, x, at), integral(f, x, a, b), root(f, x, lo, hi), total(f, k, a, b).
  In the last four, f is an expression in the variable, e.g. integral(3*x**2 + 1, x, 0, 2).
  root finds where f equals zero between lo and hi, e.g. root(x**2 - 5*x + 6, x, 2.5, 10).
  They work with units: the variable takes the unit of the limits, or the only unit that fits,
  e.g. root(h0 + v0*t - g*t**2/2, t, 0, 10) gives a time in s.
  To find a whole number such as n in (1 + x)^n, use root with comb: if the coefficient of
  x^3 is 10, n = root(comb(n, 3) - 10, n, 0, 50). Never write an equation like comb(n, 3) = 10.
FORMAT EXAMPLES (they show how to write a program; never reuse their situations or numbers)
EXAMPLE A: "A kettle draws 7 A from a 230 V supply for 150 s. How much energy does it use?"
  givens: I = 7 "A", V = 230 "V", t = 150 "s"
  steps: P = V * I; energy = P * t
EXAMPLE B: "A raffle sells 40 tickets, of which 3 win. Ana buys 2 tickets. What is the
probability that she wins at least once?"
  givens: tickets = 40 "", winners = 3 "", bought = 2 ""
  steps: losers = tickets - winners; p = 1 - comb(losers, bought) / comb(tickets, bought)
EXAMPLE C: "Evaluate the definite integral of 7 - x^2/3 from x = -1 to x = 2."
  givens: a = 7 "", b = 3 "", lo = -1 "", hi = 2 ""
  steps: area = integral(a - x**2/b, x, lo, hi)
"""
# Drafts that copy these are rejected as duplicates.
EXAMPLE_STEMS = [
    "A kettle draws 7 A from a 230 V supply for 150 s. How much energy does it use?",
    "A raffle sells 40 tickets, of which 3 win. Ana buys 2 tickets. What is the probability "
    "that she wins at least once?",
    "Evaluate the definite integral of 7 - x^2/3 from x = -1 to x = 2.",
]
EXAMPLE_NUMBERS = [{7.0, 230.0, 150.0}, {40.0, 3.0, 2.0}, {7.0, 3.0, -1.0, 2.0}]

SUBJECT_RULES = {
    "physics": "State the value of every physical constant you use, for example g = 10 m/s^2. "
               "h, c, m_e, q_e and G may be used by name without a given; their values are "
               "printed automatically.",
    "mathematics": "Write a pure mathematics question, not a physics problem. Give exact "
                   "functions or numbers. Units are normally \"\".",
    "chemistry": "Write a calculation question. State every molar mass and physical constant "
                 "you use; N_A and R may be used by name without a given, their values are "
                 "printed automatically. Units look like mol, g, g/mol, L, mol/L.",
}


def _difficulty_rule(slot: Slot) -> str:
    if slot.difficulty.value == "easy":
        return "The solution needs one formula. If the idea's method has several steps, ask only "\
               "for the first."
    count = {"medium": 2, "hard": 3}[slot.difficulty.value]
    return (f"The solution needs at least {count} linked steps: find a quantity the question does "
            "not state, then build on it. Write each as its own step. The question itself asks "
            "only for the final result. If the idea's method is shorter, extend it.")


def _repair_prompt(draft, error: str) -> str:
    """Return an agent's own program with the reason it could not run. Never mentions
    the key or any other agent, so a repair cannot steer towards an expected answer."""
    return f"""This exam question and solution program could not be executed.

{draft.model_dump_json(indent=1)}

PROBLEM: {error}

Return the whole object again with the program corrected. Every symbol in an expression must
be a given or an earlier step, and the last step must be the final formula for the answer.
{PROGRAM_RULES}"""


class AuthorAgent:
    def __init__(self, client):
        self.client = client

    def write(self, slot: Slot, avoid: list[str], feedback: str = "", brief: Brief | None = None,
              tried: tuple[str, ...] = ()) -> AuthorDraft:
        used = "\n".join(f"- {stem[:160]}" for stem in avoid[-5:]) or "- none yet"
        level = f"STUDENT LEVEL: {slot.level}\n" if slot.level else ""
        retry = f"YOUR PREVIOUS ATTEMPT WAS REJECTED: {feedback}" if feedback else ""
        if tried:
            retry += ("\nYOUR EARLIER DRAFTS FOR THIS QUESTION (all rejected; do not write any of "
                      "them again, not even with new numbers):\n"
                      + "\n".join(f"- {stem[:160]}" for stem in tried[-4:]))
        plan = ""
        if brief:
            idea = brief.idea
            plan = ("\nTHIS QUESTION" + (f"\nSITUATION: {idea.situation}\nASK FOR: {idea.find}"
                                         f"\nMETHOD: {idea.method}" if idea else "")
                    + f"\nSHAPE: {brief.shape}\nFollow the situation and method. If the shape "
                    "does not suit them, ask directly. Choose your own numbers. Write the method "
                    "with the functions listed below, e.g. integrating means integral(...).")
        constants = "".join(f"\n- You may use {c.name} = {c.value:g} {c.unit}. Use only the name "
                            f"{c.name}; do not define it and do not mention it in the question."
                            for c in slot.constants)
        return self.client.generate_structured(
            prompt=f"""You write original questions for a national competitive exam.
Write ONE {slot.difficulty.value} {slot.subject.value} question with a single numerical answer.
{_difficulty_rule(slot)}

{level}TOPIC: {slot.topic.name}
ALLOWED SCOPE: {slot.topic.scope}
The question must test exactly this topic.{plan}

RULES FOR THE QUESTION
- State every value needed. {SUBJECT_RULES[slot.subject.value]}
- Ask for exactly one quantity. Use realistic values. Do not mention a figure.
- It must have one possible reading. State directions, reference points, and conditions
  such as "starts from rest" or "frictionless".
- Write plain text such as x^2, never LaTeX or $ signs.
- Do not put answer options or the answer in the question.
- Ask for a result that needs the topic's own methods.{constants}
- easy = one formula; medium = two linked ideas; hard = three or more linked ideas.
- If you ask for an area under a curve, the curve must stay above the x-axis between the limits.
{PROGRAM_RULES}
stem: the complete question in words, exactly as the student reads it, with every value stated.
answer_unit: the unit the answer should be given in ("" for a pure number).
wrong_approaches: three typical student mistakes, each as one expression using the same
names. Each must give a different wrong value.

QUESTIONS ALREADY USED (choose a clearly different situation):
{used}
{retry}""",
            response_model=AuthorDraft,
        )


    def repair(self, draft: AuthorDraft, error: str) -> AuthorDraft:
        return self.client.generate_structured(
            prompt=_repair_prompt(draft, error), response_model=AuthorDraft)


class PlannerAgent:
    """Lists different question ideas for one topic, once per exam, from the user's syllabus."""

    def __init__(self, client):
        self.client = client

    def plan(self, topic: Topic, subject: str, level: str, count: int,
             steps: int = 2) -> TopicPlan:
        who = f" for {level} students" if level else ""
        pure = ("\n- These are pure mathematics questions: no physical quantities, units or "
                "physics stories." if subject == "mathematics" else "")
        return self.client.generate_structured(
            prompt=f"""You plan a national exam. List {count} different ideas for {subject}
questions{who}, each with a single numerical answer.

TOPIC: {topic.name}
SCOPE: {topic.scope}

- First name a different skill from the scope for each idea, so the ideas cover the scope.
  Two ideas that do the same calculation in different words count as one.
- Each method needs at least {steps} linked calculations: the first finds a quantity the
  question does not state, the next builds on it. Checking or verifying a result is not a
  calculation.
- Each must be solvable with the standard methods of this topic at this level, from data that
  the question states, and the method must be mathematically and physically correct.
- Keep to what a good textbook exercise at this level asks, not a puzzle. Each calculation is
  a direct evaluation (a formula, a count, an integral, a derivative); at most one idea may
  need solving an equation.
- The answer is one number. Never ask for an expression or for a value "in terms of" a letter.
- Avoid the most famous textbook examples.{pure}
- Give no numbers or letters for values; the question writer chooses them.

For each idea give:
skill: the part of the scope it tests, different for every idea.
situation: one sentence describing what is given.
find: the one quantity the question asks for.
method: the chain of calculations from the data to the answer, e.g. "first X from Y, then Z".
Name operations, not hand techniques: "integrate f from a to b", not "find the antiderivative
and substitute the limits".""",
            response_model=TopicPlan,
        )


class SolverAgent:
    """Blind: receives the question text only, never options, key or other reports."""

    def __init__(self, client):
        self.client = client

    def solve(self, stem: str) -> SolverDraft:
        return self.client.generate_structured(
            prompt=f"""Solve this exam question by writing a solution program.

QUESTION
{stem}

First use "reasoning" to identify what is asked and which principles apply.
Use only information stated in the question. If a needed value is not stated, or the
statements contradict each other, set solvable to false, explain in "issue", and leave givens
and steps empty. Otherwise set solvable to true and issue to "".
{PROGRAM_RULES}""",
            response_model=SolverDraft,
        )


    def repair(self, stem: str, draft: SolverDraft, error: str) -> SolverDraft:
        return self.client.generate_structured(
            prompt=f"QUESTION\n{stem}\n\n{_repair_prompt(draft, error)}",
            response_model=SolverDraft)


class TopicAgent:
    """Blind: names the question's topic from a list, without knowing the intended one."""

    NONE = "none of these"

    def __init__(self, client):
        self.client = client

    def identify(self, stem: str, topics: list[Topic]) -> str:
        order = list(topics)
        random.Random(stem).shuffle(order)  # The position must not hint at the answer.
        listing = "\n".join(f"{i}. {t.name}: {t.scope}" for i, t in enumerate(order, start=1))
        report = self.client.generate_structured(
            prompt=f"""Which topic does this exam question belong to?

QUESTION
{stem}

TOPICS
0. None of these topics
{listing}

In "reasoning", name the method a student needs to solve it. Then set "choice" to the number
of the topic whose scope contains that method. Choose 0 if no listed scope really covers it.""",
            response_model=TopicReport,
        )
        return order[report.choice - 1].name if 1 <= report.choice <= len(order) else self.NONE


class CriticAgent:
    def __init__(self, client):
        self.client = client

    def review(self, stem: str, slot: Slot) -> CriticReport:
        return self.client.generate_structured(
            prompt=f"""You review exam questions before printing. Look for real defects that would
make a well-prepared student unable to reach one definite answer. Do not solve it in detail.

QUESTION
{stem}

TOPIC: {slot.topic.name}
SCOPE: {slot.topic.scope}

In "analysis", go through the points below. Then answer each with true or false:
- enough_information: every value needed to answer is stated or is zero by the wording.
- one_interpretation: there is only one reasonable reading of what is asked, and only one
  answer (a square root or a quadratic may allow two signs or two values unless the question
  rules one out).
- consistent_and_realistic: no contradictory or physically impossible statements.
- within_topic: solving it needs the topic above and nothing outside the scope except
  basic algebra.
Standard textbook conventions and idealisations are not defects. Asking for rounding or a
unit is not a defect. If any answer is false, describe the defect in "issue"; otherwise "".""",
            response_model=CriticReport,
        )
