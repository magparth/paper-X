"""Code-only checks, item construction, and the publication gate."""

import math
import re

from app.exam.calc import (
    CELSIUS,
    CalcError,
    Formula,
    Quantity,
    Given,
    Step,
    called_functions,
    evaluate,
    integrands_below_zero,
    linked_calculations,
    literals,
    other_sign_answers,
    parse_unit,
    run_program,
    split_scale,
    same_value,
    used_names,
    written_name,
)
from app.exam.models import (
    AuthorDraft,
    Constant,
    CriticReport,
    Decision,
    DifficultyLevel,
    Item,
    QuestionType,
    Slot,
    SolverDraft,
    SolverEvidence,
    Subject,
    Verdict,
)

POLICY_VERSION = "v17-units-binomial-difficulty"

# ---- is every number the program uses actually stated? ---------------------

_WORDS = {word: float(i) for i, word in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen "
    "fourteen fifteen sixteen seventeen eighteen nineteen twenty".split())}
_WORDS |= {"twice": 2.0, "double": 2.0, "doubled": 2.0, "thrice": 3.0, "triple": 3.0,
           "half": 0.5, "third": 3.0, "quarter": 0.25, "pair": 2.0, "dozen": 12.0}
_SUPERSCRIPT = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁻", "0123456789-")
_NUMBER = re.compile(
    r"(?<![\d.])(\d[\d,]*\.?\d*|\.\d+)"
    r"(?:[eE]([+-]?\d+)|\s*(?:×|x|\*|\\times)\s*10\s*\^?\s*\{?([+\-−]?\d+)\}?)?")

# "1/2 of the tank" or "a ratio of 3 / 4" states 0.5 or 0.75; "m/s" has no digits around "/".
_FRACTION = re.compile(r"(?<![\d.])(\d+)\s*/\s*(\d+)(?![\d.])")

# Values a phrase states by convention: a fair coin lands heads with probability 1/2.
_IMPLIED = {
    r"\bcoins?\b": {0.5, 2.0},
    r"\b(die|dice)\b": {6.0, 1 / 6},
    r"\b(two|pair of) dice\b": {36.0},
    r"(?s)(?=.*\b(deck|pack)\b)(?=.*\bcards?\b)|\b52-card\b": {52.0, 4.0, 13.0, 26.0, 12.0},
}


def stem_numbers(stem: str) -> set[float]:
    text = stem.translate(_SUPERSCRIPT)
    found = {value for word, value in _WORDS.items()
             if re.search(rf"\b{word}\b", text, re.I)}
    for digits, exponent_e, exponent_ten in _NUMBER.findall(text):
        base = float(digits.replace(",", ""))
        found.add(base)
        exponent = int((exponent_e or exponent_ten or "0").replace("−", "-"))
        if exponent and abs(exponent) < 100:
            found.add(base * 10.0**exponent)
    for pattern, values in _IMPLIED.items():
        if re.search(pattern, text, re.I):
            found |= values
    for top, bottom in _FRACTION.findall(text):
        if float(bottom):
            found.add(float(top) / float(bottom))
    return found


_UNIT_AFTER = re.compile(r"\s*([A-Za-zµμΩÅ°%][^\s,;:]*)")


def _si(value: float, unit) -> tuple[float, str]:
    """A value in SI, with its dimension, so 10 kg never stands in for 10 m/s^2."""
    quantity = Quantity(value, unit).to_base_units()
    return abs(float(quantity.magnitude)), str(quantity.dimensionality)


# English words that pint also reads as units ("in" is an inch, "at" an atmosphere).
_NOT_UNITS = {"a", "an", "at", "in", "of", "on", "or", "to", "by", "is", "as", "it", "and", "for",
              "from", "per", "each", "with", "the", "times", "more", "less", "out",
              # single-letter variables: "2t + 3" is not 2 tonnes
              "t", "x", "y", "z", "n", "k", "r", "p", "q", "u", "v", "i", "j", "e"}


def _unit_word(word: str) -> str:
    """'J/(mol*K).)' -> 'J/(mol*K)': drop end punctuation and unmatched brackets."""
    while word and (word[-1] in ".,;:" or (word[-1] == ")" and word.count(")") > word.count("("))):
        word = word[:-1]
    return word


def _stated_with_units(stem: str) -> list[tuple[tuple[int, int], tuple[float, str]]]:
    """Each number written with a unit: its place in the text and its SI value and dimension.

    "6400 km" is 6.4e6 [length]; "25 °C" is 298.15 [temperature], kept apart from a bare
    25 K. A word that is not a unit ("5 students") gives no entry.
    """
    text = stem.translate(_SUPERSCRIPT)
    found = []
    for match in _NUMBER.finditer(text):
        digits, exponent_e, exponent_ten = match.groups()
        exponent = int((exponent_e or exponent_ten or "0").replace("−", "-"))
        value = float(digits.replace(",", "")) * 10.0 ** (exponent if abs(exponent) < 100 else 0)
        after = text[match.end():]
        if re.match(rf"\s*{CELSIUS}", after):
            for kelvin in (value + 273.15, value + 273.0):
                found.append((match.span(), _si(kelvin, parse_unit("K"))))
            found.append((match.span(), (abs(value), "celsius")))
            continue
        unit = _UNIT_AFTER.match(after)
        if not unit or re.split(r"[\^*/·]", _unit_word(unit.group(1)))[0].lower() in _NOT_UNITS:
            continue
        word = _unit_word(unit.group(1))
        per = re.match(r"\s+per\s+([A-Za-z]+)", after[unit.end():])
        for written in ([f"{word}/{per.group(1)}"] if per else []) + [word]:
            try:
                found.append((match.span(), _si(value, parse_unit(written))))
                break
            except Exception:
                continue
    return found


def stem_quantities(stem: str) -> set[tuple[float, str]]:
    """Stated values with their units, in SI: "6400 km" states 6.4e6 m, "25 °C" 298.15 K."""
    return {quantity for _, quantity in _stated_with_units(stem)}


def _in_si(given: Given) -> tuple[float, str] | None:
    try:
        scale, unit = split_scale(given.unit)
        return _si(given.value * scale, parse_unit(unit))
    except Exception:
        return None


def ungrounded(stem: str, givens: list[Given], steps: list[Step]) -> list[str]:
    """Data a program relies on that the question never states (e.g. assuming g).

    A given with a unit must match a number written with that kind of unit, or a bare
    number: "10 kg" does not state g = 10 m/s^2, and "25 °C" does not state 25 K.
    """
    text = stem.translate(_SUPERSCRIPT)
    stated = stem_numbers(stem)
    with_units = _stated_with_units(stem)

    def is_stated(value: float, among=stated) -> bool:
        return value == 0 or any(math.isclose(abs(value), s, rel_tol=1e-6) for s in among)

    def given_stated(g: Given) -> bool:
        si = _in_si(g)
        if si is None or si[1] == "dimensionless":
            return is_stated(g.value)
        if any(dimension == si[1] and math.isclose(si[0], value, rel_tol=1e-6)
               for _, (value, dimension) in with_units):
            return True
        # A bare number may stand for it, but not one already written with another unit.
        other = {span for span, (_, dimension) in with_units if dimension != si[1]}
        other -= {span for span, (_, dimension) in with_units if dimension == si[1]}
        other |= {span for span, (_, dimension) in with_units if dimension == "celsius"}
        bare = text
        for begin, end in sorted(other, reverse=True):
            bare = bare[:begin] + " " * (end - begin) + bare[end:]
        return is_stated(g.value, stem_numbers(bare))

    problems = [f"{g.name} = {g.value:g} {g.unit}".strip() for g in givens
                if not given_stated(g)]
    for step in steps:
        for value in literals(step.expression):
            # Whole numbers and halves are formula coefficients; 9.8 is data.
            if value * 2 != int(value * 2) and not is_stated(value):
                problems.append(f"constant {value:g} in '{step.expression}'")
    return problems


def apply_constants(draft: AuthorDraft, constants: list[Constant]) -> AuthorDraft:
    """Print an allowed constant in the question whenever the solution relies on it."""
    for constant in constants:
        stated = [g for g in draft.givens if g.name == constant.name
                  and not ungrounded(draft.stem, [g], [])]
        if stated:
            continue
        # Drop the author's own unstated definition, e.g. a step "g = 9.8".
        givens = [g for g in draft.givens if g.name != constant.name]
        steps = [s for s in draft.steps
                 if s.name != constant.name or used_names(s.expression)]
        if not any(constant.name in used_names(s.expression) for s in steps):
            continue
        value = f"{constant.name} = {constant.value:g} {constant.unit}".strip()
        draft = draft.model_copy(update={
            "stem": f"{draft.stem.strip()} (Take {value}.)",
            "givens": givens + [Given(**constant.model_dump())],
            "steps": steps,
        })
    return draft


# Physics questions often need these; the author may use them by name, and the value is then
# printed in the question, so nothing is assumed. Only names the program leaves undefined.
STANDARD_CONSTANTS = {
    Subject.PHYSICS: [
        Constant(name="h", value=6.63e-34, unit="J*s"),
        Constant(name="c", value=3.0e8, unit="m/s"),
        Constant(name="m_e", value=9.11e-31, unit="kg"),
        Constant(name="q_e", value=1.6e-19, unit="C"),
        Constant(name="G", value=6.67e-11, unit="N*m^2/kg^2"),
    ],
    Subject.CHEMISTRY: [
        Constant(name="N_A", value=6.02e23, unit="1/mol"),
        Constant(name="R", value=8.314, unit="J/(mol*K)"),
    ],
}


def _unit_of(given: Given):
    try:
        return 1.0 * parse_unit(split_scale(given.unit)[1])
    except CalcError:
        return 1.0 * parse_unit("")


def apply_standard_constants(draft: AuthorDraft, taken: list[Constant],
                             subject: Subject = Subject.PHYSICS) -> AuthorDraft:
    """Add a standard constant the program uses but never defines (the user's own win)."""
    own = {c.name for c in taken}
    for constant in STANDARD_CONSTANTS.get(subject, []):
        unit = parse_unit(constant.unit)
        # The author's unstated value of the same quantity (q_e = 1.602e-19 C) is replaced.
        guessed = [g for g in draft.givens if g.name == constant.name
                   and ungrounded(draft.stem, [g], [])
                   and _unit_of(g).is_compatible_with(unit)]
        draft = draft.model_copy(update={"givens": [g for g in draft.givens if g not in guessed]})
        defined = {g.name for g in draft.givens} | {s.name for s in draft.steps}
        if constant.name in own or constant.name in defined:
            continue
        if not any(constant.name in used_names(s.expression) for s in draft.steps):
            continue
        value = f"{constant.name} = {constant.value:g} {constant.unit}"
        draft = draft.model_copy(update={
            "stem": f"{draft.stem.strip()} (Take {value}.)",
            "givens": draft.givens + [Given(**constant.model_dump())],
        })
    return draft


# ---- building the question, key, options and solution ----------------------

def show(value: float) -> str:
    """Whole numbers exactly, everything else to three significant figures."""
    # Relative, so 4e-19 J is not taken for the whole number 0.
    if _whole(value) and abs(value) < 1e6:
        return str(round(value))
    if 1e-3 <= abs(value) < 1e6:
        rounded = float(f"{value:.3g}")
        digits = max(0, 2 - math.floor(math.log10(abs(rounded))))
        return f"{rounded:.{digits}f}"
    mantissa, exponent = f"{value:.2e}".split("e")
    return f"{mantissa} × 10^{int(exponent)}"


# A step's unit is shown by name when it has one: "V/ohm" is printed as "A".
_NAMED_UNITS = ["A", "V", "W", "ohm", "N", "J", "Pa", "C"]


def _named(quantity):
    units = dict(quantity.unit_items())
    if len(units) < 2:
        return quantity
    for name in _NAMED_UNITS:
        if name == "J" and {"newton", "meter"} <= set(units):
            continue  # N*m may be a torque, not an energy
        unit = parse_unit(name)
        if quantity.is_compatible_with(unit):
            return quantity.to(unit)
    return quantity


# "a / b * 100" with answer_unit "%" is already a percentage, not a fraction to convert.
_TIMES_100 = re.compile(r"(\*\s*100(\.0*)?(?![\d.])|(?<![\w.])100(\.0*)?\s*\*)")


def _whole(value: float) -> bool:
    return value == 0 or (round(value) != 0 and abs(value - round(value)) < 1e-9 * abs(value))


def _with_unit(value: float, unit: str) -> str:
    return f"{show(value)} {unit}".strip()


def build_item(draft: AuthorDraft, slot: Slot) -> Item:
    """Compute key, options and worked solution. Raises CalcError if impossible."""
    names = run_program(draft.givens, draft.steps)
    raw_unit = draft.answer_unit.strip()
    unit = parse_unit(raw_unit)
    label = "" if unit == parse_unit("") else raw_unit
    final = draft.steps[-1]
    scale = 100 if unit == parse_unit("%") and _TIMES_100.search(final.expression) else 1

    def in_unit(quantity) -> float:
        if not quantity.is_compatible_with(unit):
            raise CalcError(f"answer has units '{quantity.units}', not '{raw_unit}'")
        return float(quantity.to(unit).magnitude) / scale

    key = in_unit(names[final.name])
    if not label and {"radian", "degree"} & {u for u, _ in names[final.name].unit_items()}:
        raise CalcError("the answer is an angle, so answer_unit must be radian or degree")
    if not 1e-30 < abs(key) < 1e30:
        raise CalcError("the answer is zero or out of a sensible range")

    stem = draft.stem.strip()
    if label:
        stem += f" (Answer in {label}.)"
    if not _whole(key):
        stem += " (Round to three significant figures.)"

    solution = [f"{g.name} = {_with_unit(g.value, g.unit)}" for g in draft.givens]
    for step in draft.steps:
        quantity = names[step.name]
        step_name = written_name(step, draft.givens, draft.steps)
        if isinstance(quantity, Formula):
            solution.append(f"{step_name} = {step.expression.split('=')[-1].strip()}")
            continue
        if step is final:
            result = _with_unit(key, label)
        else:
            quantity = _named(quantity)
            symbol = "" if quantity.unitless else f"{quantity.units:~P}"
            result = _with_unit(float(quantity.magnitude), symbol)
        formula = step.expression.split("=")[-1].strip()
        solution.append(f"{step_name} = {formula} = {result}")

    options, correct = [], None
    if slot.question_type == QuestionType.SINGLE_MCQ:
        options, correct = _options(draft, names, key, label, in_unit)
    return Item(
        stem=stem, answer=_with_unit(key, label), answer_value=key, answer_unit=label,
        options=options, correct_option=correct, solution=solution, draft=draft,
    )


def _options(draft, names, key, label, in_unit) -> tuple[list[str], int]:
    """Key plus three computed distractors, clearly different, in numeric order."""
    candidates = []
    for wrong in draft.wrong_approaches:
        try:
            candidates.append(in_unit(evaluate(wrong.expression, names)))
        except CalcError:
            continue  # An unusable mistake is simply not offered.
    # Stopping one step early is a real mistake; a bare multiple of the key is a guess.
    for step in reversed(draft.steps[:-1]):
        value = names[step.name]
        if not isinstance(value, Formula) and value.is_compatible_with(parse_unit(label)):
            candidates.append(in_unit(value))
    whole = _whole(key)
    fallbacks = [key * factor for factor in (2, 0.5, 1.5, 0.75, 1.25, 3, 4, 0.6, 0.4)]
    candidates += [v for v in fallbacks if not whole or v == round(v)]
    if whole:  # small keys such as 1 or 3
        candidates += [key + d for d in (1, 2, 3, 4)]

    chosen = [key]
    for value in candidates:
        plausible = 0.02 < abs(value / key) < 50
        if not label and 0 < key < 1:  # probability-like: 1.9 would give itself away
            plausible = plausible and 0 < value < 1
        distinct = all(abs(value - c) > 0.05 * max(abs(value), abs(c)) for c in chosen)
        if plausible and distinct:
            chosen.append(value)
        if len(chosen) == 4:
            break
    if len(chosen) < 4:
        raise CalcError("could not compute three distinct wrong options")
    ordered = sorted(chosen)
    return [_with_unit(v, label) for v in ordered], ordered.index(key) + 1


# ---- defects code can prove ------------------------------------------------

def stem_defects(stem: str) -> list[str]:
    defects = []
    if re.search(r"\b(figure|diagram|graph|table|image)\b.{0,25}\b(shown|below|above|given)\b"
                 r"|\bshown (in|below|above)\b", stem, re.I):
        defects.append("The question refers to a figure that does not exist.")
    if re.search(r"\(?\b[Aa1][).]\s.+\(?\b[Bb2][).]\s.+\(?\b[Cc3][).]\s", stem, re.S):
        defects.append("The question text contains its own options.")
    if re.search(r"\\[a-zA-Z(\[]|\$", stem):
        defects.append("The question contains LaTeX or $ signs; write plain text.")
    if stem.count("?") > 1 or re.search(
            r"\b(then|and|also)\s+(find|calculate|determine|compute|evaluate)\b", stem, re.I):
        defects.append("The question asks more than one thing.")
    return defects


def area_defects(draft: AuthorDraft) -> list[str]:
    """Below the x-axis, "area" may mean the signed integral or the enclosed region."""
    if not (re.search(r"\bareas?\b", draft.stem, re.I)
            and re.search(r"\b(curves?|parabolas?|graphs?|functions?|x-axis)\b|\b[a-z]\(x\)|\by\s*=",
                          draft.stem, re.I)):
        return []
    if not any("integral" in called_functions(s.expression) for s in draft.steps):
        return ["An area under a curve must be calculated with integral() so it can be checked."]
    if integrands_below_zero(draft.givens, draft.steps):
        return ["The curve goes below the x-axis, so 'area' is ambiguous. Use a curve that "
                "stays above it between the limits."]
    return []


_SIGN_STATED = re.compile(
    r"\b(positive|increasing|non-?negative)\b|greater than (0|zero)\b|>\s*0", re.I)


def sign_defects(draft: AuthorDraft, subject: Subject | None) -> list[str]:
    """A square root also has a negative value; in mathematics that is often a second answer."""
    if subject != Subject.MATHEMATICS or _SIGN_STATED.search(draft.stem):
        return []
    try:
        others = other_sign_answers(draft.givens, draft.steps)
    except CalcError:
        return []
    if not others:
        return []
    return [f"Two answers: the negative square root gives {show(float(others[0].magnitude))} "
            "as well. State which sign applies, for example that the ratio is positive."]


# A minimum only: enough linked steps do not prove that a question is hard.
# How many linked calculations the planner and author aim for ...
MIN_CALCULATIONS = {DifficultyLevel.EASY: 1, DifficultyLevel.MEDIUM: 2, DifficultyLevel.HARD: 3}
# ... and how many a draft needs to be accepted. A hard draft with two real steps still passes:
# rejecting it cost more questions than it protected (Colab final run, December 2026).
ACCEPT_CALCULATIONS = {DifficultyLevel.EASY: 1, DifficultyLevel.MEDIUM: 2, DifficultyLevel.HARD: 2}


def difficulty_defects(draft: AuthorDraft, difficulty: DifficultyLevel) -> list[str]:
    count, needed = linked_calculations(draft.givens, draft.steps), ACCEPT_CALCULATIONS[difficulty]
    if count >= needed:
        return []
    return [f"Too simple: the solution has {count} linked calculation(s), but a "
            f"{difficulty.value} question needs at least {needed}."]


def author_defects(draft: AuthorDraft, difficulty: DifficultyLevel | None = None,
                   subject: Subject | None = None) -> list[str]:
    defects = stem_defects(draft.stem)
    missing = ungrounded(draft.stem, draft.givens, draft.steps)
    if missing:
        defects.append("The question does not state: " + "; ".join(missing) + ". State it, or "
                       "if it follows from stated values (such as 6*6 outcomes), compute it in a "
                       "step instead of making it a given.")
    defects += area_defects(draft)
    defects += sign_defects(draft, subject)
    if difficulty is not None:
        defects += difficulty_defects(draft, difficulty)
    return defects


def duplicate_of(stem: str, earlier: list[str], threshold: float = 0.7) -> str | None:
    """The earlier question with the same wording apart from the numbers, if any."""
    def words(text: str) -> set[str]:
        return set(re.findall(r"[a-z]{3,}", text.lower()))

    mine = words(stem)
    for other in earlier:
        theirs = words(other)
        if len(mine & theirs) / max(1, len(mine | theirs)) >= threshold:
            return other
    return None


def is_duplicate(stem: str, earlier: list[str], threshold: float = 0.7) -> bool:
    return duplicate_of(stem, earlier, threshold) is not None


def copies_numbers(draft: AuthorDraft, examples: list[set[float]]) -> bool:
    """A draft whose stated numbers are exactly those of a prompt example copied it."""
    numbers = {float(g.value) for g in draft.givens}
    return len(numbers) >= 3 and numbers in examples


# ---- judging the evidence --------------------------------------------------

def judge_solver(label: str, model: str, draft: SolverDraft, item: Item) -> SolverEvidence:
    """Execute a blind solver's program and compare it with the computed key."""
    def evidence(status: str, detail: str) -> SolverEvidence:
        return SolverEvidence(solver=label, model=model, status=status,
                              detail=detail, draft=draft)

    if not draft.solvable:
        return evidence("unsolvable", draft.issue or "reported as unsolvable")
    try:
        names = run_program(draft.givens, draft.steps)
        assumed = ungrounded(item.stem, draft.givens, draft.steps)
    except CalcError as exc:
        return evidence("unusable", str(exc))
    if assumed:
        return evidence("unusable", "used data not in the question: " + "; ".join(assumed))
    answer = names[draft.steps[-1].name]
    key = run_program(item.draft.givens, item.draft.steps)[item.draft.steps[-1].name]
    status = "agrees" if same_value(answer, key) else "disagrees"
    return evidence(status, f"computed {answer.magnitude:.6g} {answer.units}")


def decide(defects: list[str], solvers: list[SolverEvidence], topic: str,
           topic_found: str | None, critic: CriticReport | None) -> Verdict:
    """ACCEPT only on complete, unanimous evidence. Definite defects outrank gaps."""
    failures, missing = list(defects), []
    for evidence in solvers:
        text = f"{evidence.solver} ({evidence.model}) {evidence.status}: {evidence.detail}"
        if evidence.status in ("disagrees", "unsolvable"):
            failures.append(text)
        elif evidence.status == "unusable":
            missing.append(text)
    if len({e.model for e in solvers}) < 2:
        missing.append("Evidence from two different solver models is required.")
    if topic_found is None:
        missing.append("Topic check is missing.")
    elif topic_found != topic:
        failures.append(f"Wrong topic: expected '{topic}', found '{topic_found}'.")
    if critic is None:
        missing.append("Critic report is missing.")
    else:
        failures += [
            f"Critic: '{name}' is false. {critic.issue}".strip()
            for name in ("enough_information", "one_interpretation",
                         "consistent_and_realistic", "within_topic")
            if not getattr(critic, name)
        ]
    decision = (Decision.REJECT if failures
                else Decision.ABSTAIN if missing
                else Decision.ACCEPT)
    return Verdict(decision=decision, failures=failures, missing=missing)
