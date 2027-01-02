import math
import json

import pytest
from pydantic import ValidationError

from app.exam.calc import (
    CalcError,
    Given,
    Quantity,
    Step,
    evaluate,
    linked_calculations,
    run_program,
    same_value,
)
from app.exam.checks import (
    POLICY_VERSION,
    apply_constants,
    author_defects,
    build_item,
    decide,
    is_duplicate,
    judge_solver,
    show,
    stem_numbers,
    ungrounded,
)
from app.exam.models import (
    AgentModels,
    AuthorDraft,
    CriticReport,
    Decision,
    DifficultyLevel,
    ExamConfig,
    Slot,
    SolverDraft,
    Subject,
    Constant,
    Idea,
    TopicPlan,
    TopicReport,
)
from app.exam.pipeline import ExamBuilder
from app.exam.agents import EXAMPLE_NUMBERS, EXAMPLE_STEMS
from app.exam.checks import copies_numbers
from app.exam.variety import brief

STEM = "A car starts from rest and accelerates at 3 m/s^2 for 8 s. How far does it travel?"


def draft(stem=STEM, formula="a*t**2/2", unit="m", **extra):
    return AuthorDraft(
        idea="x", stem=stem, answer_unit=unit,
        givens=[Given(name="a", value=3, unit="m/s^2"), Given(name="t", value=8, unit="s")],
        steps=[Step(name="s", expression=formula)], **extra)


def solver(formula="a*t**2/2", a=3, **extra):
    fields = dict(
        reasoning="r", solvable=True, issue="",
        givens=[Given(name="a", value=a, unit="m/s^2"), Given(name="t", value=8, unit="s")],
        steps=[Step(name="s", expression=formula)])
    return SolverDraft(**{**fields, **extra})


def critic(**extra):
    fields = dict(analysis="a", enough_information=True, one_interpretation=True,
                  consistent_and_realistic=True, within_topic=True, issue="")
    return CriticReport(**{**fields, **extra})


def slot(kind="single_mcq"):
    return Slot(slot_id="S1-Q001", section="A", subject="physics",
                topic={"name": "Kinematics", "scope": "motion"}, question_type=kind,
                difficulty="easy", marks=4, negative_marks=1)


# ---- calculation -------------------------------------------------------------

@pytest.mark.parametrize("expression, expected", [
    ("2 + 3*4", 14), ("2^3", 8), ("y = 6/4", 1.5), ("comb(5, 2)", 10),
    ("integral(3*x**2 + 2*x, x, 1, 3)", 34), ("derivative(x**3, x, 2)", 12),
    ("root(x**2 - 5*x + 6, x, 2.5, 10)", 3), ("total(k**2, k, 1, 4)", 30),
    ("round(2/3, 2)", 2/3), ("ln(e)", 1), ("sqrt(16)", 4),
])
def test_expressions(expression, expected):
    assert evaluate(expression, {}).magnitude == pytest.approx(expected)


@pytest.mark.parametrize("expression", [
    "__import__('os').system('echo x')", "(1).__class__", "[1 for x in y]", "open('f')",
    "1/0", "(-4)**0.5", "factorial(10**9)", "9**9**9**9", "unknown + 1", "",
    "root(x**2 - 5*x + 6, x, 0, 10)",
])
def test_unsafe_or_invalid_expressions_are_refused(expression):
    with pytest.raises(CalcError):
        evaluate(expression, {})


def test_units_are_tracked_and_mismatches_refused():
    names = run_program([Given(name="v", value=72, unit="km/hour"),
                         Given(name="t", value=10, unit="s")],
                        [Step(name="d", expression="v*t")])
    assert same_value(names["d"], Quantity(200, "m"))
    with pytest.raises(CalcError):
        evaluate("v + t", names)


def test_zero_fits_any_unit_and_cancellation_is_exact():
    names = {"v": Quantity(20, "m/s"), "zero": Quantity(0.0), "g": Quantity(10, "m/s^2"),
             "q": Quantity(30, "degree")}
    assert evaluate("zero**2 - v**2", names).magnitude == -400
    assert evaluate("g/2 - g*sin(q)", names).magnitude == 0
    with pytest.raises(CalcError):
        evaluate("v + 1", names)


def test_written_zero_fits_any_unit_but_a_zero_value_does_not_hide_a_unit_error():
    names = {"t": Quantity(10, "s"), "a": Quantity(1, "m/s^2"), "v": Quantity(5, "m/s"),
             "u": Quantity(0, "m/s")}
    assert same_value(evaluate("0*t + a*t**2/2", names), Quantity(50, "m"))
    assert same_value(evaluate("a*t**2/2 - 0*t", names), Quantity(50, "m"))
    with pytest.raises(CalcError):
        evaluate("v - u/t", names)  # meant (v - u)/t; u = 0 must not hide the slip


def physics(*steps, **givens):
    values = {"h0": (20, "m"), "v0": (15, "m/s"), "g": (10, "m/s^2"), **givens}
    return run_program([Given(name=n, value=v, unit=u) for n, (v, u) in values.items()],
                       [Step(name=f"s{i}", expression=e) for i, e in enumerate(steps)])


def test_calculus_keeps_units():
    landing = physics("h0 + v0*t - g*t**2/2", "root(s0, t, 0, 10)")["s1"]
    assert same_value(landing, Quantity(4, "s"))
    moved = physics("integral(v0 - g*t, t, 0, 1)")["s0"]
    assert same_value(moved, Quantity(10, "m"))
    timed = physics("integral(a*t + b, t, lo, hi)", a=(2, "m/s^2"), b=(1, "m/s"),
                    lo=(0, "s"), hi=(4, "s"))["s0"]
    assert same_value(timed, Quantity(20, "m"))
    slope = physics("derivative(h0 + v0*t - g*t**2/2, t, 1)")["s0"]
    assert same_value(slope, Quantity(5, "m/s"))


@pytest.mark.parametrize("steps, givens", [
    (["integral(v0 - g*t, t, lo, hi)"], {"lo": (0, "s"), "hi": (2, "m")}),  # mixed limits
    (["integral(t + h0*t, t, 0, 1)"], {}),  # no unit for t fits
    (["total(v0*k, k, lo, 3)"], {"lo": (1, "s")}),
])
def test_calculus_with_unclear_units_is_refused(steps, givens):
    with pytest.raises(CalcError):
        physics(*steps, **givens)


def test_function_names_can_name_values():
    names = run_program([Given(name="a", value=2, unit=""), Given(name="hi", value=3, unit="")],
                        [Step(name="integral", expression="integral(a*x**2, x, 0, hi)"),
                         Step(name="average", expression="integral / hi")])
    assert names["average"].magnitude == pytest.approx(6)
    assert linked_calculations([Given(name="a", value=2, unit=""), Given(name="hi", value=3, unit="")],
                               [Step(name="integral", expression="integral(a*x**2, x, 0, hi)"),
                                Step(name="double", expression="2*integral")]) == 1
    with pytest.raises(CalcError):
        run_program([], [Step(name="pi", expression="3")])


@pytest.mark.parametrize("expression, expected", [
    ("sin(q)", 0.5), ("sin(q*pi/180)", 0.5), ("sin(pi/180*q)", 0.5), ("sin(q*(pi/180))", 0.5),
    ("sin(2*(q*pi/180))", 3**0.5 / 2), ("sin(asin(0.5)*180/pi)", 0.5), ("sin(pi/6)", 0.5),
])
def test_manual_angle_conversion_is_not_applied_twice(expression, expected):
    value = evaluate(expression, {"q": Quantity(30, "degree")})
    assert value.magnitude == pytest.approx(expected)


def test_degrees_are_converted_for_trigonometry():
    assert evaluate("sin(x)", {"x": Quantity(30, "degree")}).magnitude == pytest.approx(0.5)


# ---- question construction and code checks -----------------------------------

def test_key_options_and_solution_are_computed():
    item = build_item(draft(wrong_approaches=[
        {"mistake": "forgot half", "expression": "a*t**2"},
        {"mistake": "units are wrong", "expression": "a*t"}]), slot())
    assert item.answer == "96 m"
    assert item.options[item.correct_option - 1] == "96 m"
    assert "192 m" in item.options and len(set(item.options)) == 4
    assert item.solution[-1] == "s = a*t**2/2 = 96 m"


def test_answer_in_wrong_dimension_is_refused():
    with pytest.raises(CalcError, match="units"):
        build_item(draft(formula="a*t"), slot())


def test_probability_options_stay_below_one():
    d = AuthorDraft(idea="x", stem="A fair choice among 4 cards, 3 of them red. P(red)?",
                    answer_unit="", givens=[Given(name="n", value=4), Given(name="r", value=3)],
                    steps=[Step(name="p", expression="r/n")],
                    wrong_approaches=[{"mistake": "inverted", "expression": "n/r"}])
    assert all(0 < float(o) < 1 for o in build_item(d, slot()).options)


def test_numbers_in_text():
    assert {3.0, 8.0} <= stem_numbers(STEM)
    assert 3e8 in stem_numbers("light at 3 × 10^8 m/s")
    assert 3e8 in stem_numbers("light at 3 × 10⁸ m/s")
    assert 2.0 in stem_numbers("Two dice")
    assert 1200.0 in stem_numbers("a mass of 1,200 kg")


def test_unstated_data_is_detected():
    assert ungrounded("It falls 20 m.", [Given(name="g", value=9.8, unit="m/s^2")], [])
    assert ungrounded("It falls 20 m.", [], [Step(name="t", expression="(2*20/9.8)**0.5")])
    assert author_defects(draft()) == []


def test_figures_and_embedded_options_are_detected():
    assert author_defects(draft(stem=STEM + " Use the figure shown."))
    assert author_defects(draft(stem=STEM + " (A) 1 m (B) 2 m (C) 3 m"))


def test_rounding():
    assert [show(v) for v in (96.0, 1 / 3, 1234.5, 9.999, 3e8, -2.5)] == [
        "96", "0.333", "1230", "10.0", "3.00 × 10^8", "-2.50"]


def test_percent_times_100_is_not_counted_twice():
    def percent(formula):
        d = AuthorDraft(idea="x", stem="A 3.0 g sample holds 1.0 g of hydrogen. Find the mass percentage.",
                        answer_unit="%", givens=[Given(name="m", value=3.0, unit="g"),
                                                 Given(name="h", value=1.0, unit="g")],
                        steps=[Step(name="p", expression=formula)])
        return build_item(d, slot()).answer
    assert percent("h / m * 100") == percent("100 * h / m") == percent("h / m") == "33.3 %"


def test_rounded_halves_get_a_rounding_note():
    d = draft(stem="A car starts from rest and accelerates at 3 m/s^2 for 8 s. How far?")
    d.givens[1].value = 9.219544457  # s = 127.5 m, shown as 128
    assert "Round to three" in build_item(d, slot()).stem
    assert "Round to three" not in build_item(draft(), slot()).stem  # 96 m is exact


def test_duplicates_ignore_numbers():
    assert is_duplicate(STEM.replace("8", "5"), [STEM])
    assert not is_duplicate("Find the sum of the first ten terms of a series.", [STEM])


# ---- decision policy -----------------------------------------------------------

def evidence(a=None, b=None):
    item = build_item(draft(), slot())
    return [judge_solver("solver_b", "small", b or solver(), item),
            judge_solver("solver_a", "large", a or solver(), item)]


def test_unanimous_evidence_is_accepted():
    assert decide([], evidence(), "T", "T", critic()).decision == Decision.ACCEPT


@pytest.mark.parametrize("verdict, expected", [
    (lambda: decide(["defect"], evidence(), "T", "T", critic()), Decision.REJECT),
    (lambda: decide([], evidence(a=solver("a*t**2")), "T", "T", critic()), Decision.REJECT),
    (lambda: decide([], evidence(a=solver("a*t")), "T", "T", critic()), Decision.REJECT),
    (lambda: decide([], evidence(b=solver(solvable=False)), "T", "T", critic()), Decision.REJECT),
    (lambda: decide([], evidence(), "T", "T", critic(one_interpretation=False)), Decision.REJECT),
    (lambda: decide([], evidence(a=solver(a=4)), "T", "T", critic()), Decision.ABSTAIN),
    (lambda: decide([], evidence(a=solver(steps=[])), "T", "T", critic()), Decision.ABSTAIN),
    (lambda: decide([], evidence(), "T", "T", None), Decision.ABSTAIN),
    (lambda: decide([], evidence()[:1], "T", "T", critic()), Decision.ABSTAIN),
    (lambda: decide([], [], "T", None, None), Decision.ABSTAIN),
    (lambda: decide([], evidence(), "T", "other", critic()), Decision.REJECT),
    (lambda: decide([], evidence(), "T", None, critic()), Decision.ABSTAIN),
    # A definite defect is not hidden by another agent's missing evidence.
    (lambda: decide([], evidence(a=solver("a*t**2"), b=solver(steps=[])), "T", "T", None),
     Decision.REJECT),
])
def test_anything_less_is_not_accepted(verdict, expected):
    assert verdict().decision == expected


def test_solvers_must_be_different_models():
    with pytest.raises(ValidationError):
        AgentModels(solver_a="same", solver_b="same")


# ---- whole pipeline with scripted models -----------------------------------------

QUESTIONS = [
    STEM,
    "A runner leaves home from rest and speeds up at 3 m/s^2 during 8 s. Find the distance.",
]


IDEAS = [Idea(situation=f"situation {i}", find=f"quantity {i}", method=f"method {i}")
         for i in range(6)]


class Script:
    """Stands in for every model and records what each agent was shown."""

    def __init__(self, solver_reply=None, topic_choice=1):
        self.topic_choice = topic_choice
        self.prompts, self.written = [], 0
        self.solver_reply = solver_reply or solver()

    def __call__(self, model, temperature, seed):
        return self

    def generate_structured(self, prompt, response_model):
        self.prompts.append((response_model, prompt))
        if response_model is AuthorDraft:
            self.written += "could not be executed" not in prompt
            return draft(stem=QUESTIONS[(self.written - 1) % 2], wrong_approaches=[
                {"mistake": "SECRET-MISTAKE", "expression": "a*t**2"}])
        if response_model is TopicReport:
            return TopicReport(reasoning="r", choice=self.topic_choice)
        if response_model is TopicPlan:
            return TopicPlan(ideas=IDEAS)
        return self.solver_reply if response_model is SolverDraft else critic()


def config(**extra):
    fields = dict(
        exam_id="t1", title="Test", duration_minutes=10, max_attempts_per_question=2,
        refill_rounds=0,
        sections=[dict(name="A", subject="physics", question_type="single_mcq", count=2, difficulty="easy",
                       marks=4, topics=[dict(name="Kinematics", scope="motion")])])
    return ExamConfig(**{**fields, **extra})


def build(tmp_path, script, **extra):
    return ExamBuilder(config(**extra), root=tmp_path, make_client=script, log=lambda *_: None)


def test_exam_is_issued_with_separate_key(tmp_path):
    builder = build(tmp_path, Script())
    assert builder.run()
    paper = (builder.folder / "paper.html").read_text(encoding="utf-8")
    key = json.loads((builder.folder / "CONFIDENTIAL_key.json").read_text(encoding="utf-8"))
    assert len(key) == 2 and key[0]["answer"] == "96 m"
    assert "qwen" not in paper and "a*t" not in paper and "Maximum marks: 8" in paper


def test_solvers_never_see_key_or_options(tmp_path):
    script = Script()
    build(tmp_path, script).run()
    seen = [p for kind, p in script.prompts if kind is not AuthorDraft]
    assert seen and not any("96" in p or "192" in p or "SECRET" in p for p in seen)


def test_no_paper_when_questions_cannot_be_verified(tmp_path):
    builder = build(tmp_path, Script(solver("a*t**2")))
    assert not builder.run()
    assert not (builder.folder / "paper.html").exists()
    report = json.loads((builder.folder / "report.json").read_text())
    assert report["status"] == "incomplete" and report["attempts"] == 4


def test_rerun_resumes_without_regenerating(tmp_path):
    build(tmp_path, Script()).run()
    again = Script()
    assert build(tmp_path, again).run()
    assert again.prompts == []


def test_changed_config_cannot_reuse_exam_id(tmp_path):
    build(tmp_path, Script()).run()
    with pytest.raises(ValueError, match="different"):
        build(tmp_path, Script(), title="Other").run()


def test_tampered_record_blocks_issue(tmp_path):
    builder = build(tmp_path, Script())
    builder.run()
    path = builder.folder / "attempts.jsonl"
    path.write_text(path.read_text(encoding="utf-8").replace('"correct_option":', '"correct_option":1'),
                    encoding="utf-8")
    with pytest.raises(RuntimeError, match="Final audit"):
        build(tmp_path, Script()).run()


def test_questions_from_earlier_exams_are_not_reused(tmp_path):
    build(tmp_path, Script()).run()
    assert not build(tmp_path, Script(), exam_id="t2").run()


def test_server_outage_stops_instead_of_burning_attempts(tmp_path):
    class Offline(Script):
        def generate_structured(self, prompt, response_model):
            raise RuntimeError("failed") from ConnectionError("refused")

    builder = build(tmp_path, Offline())
    with pytest.raises(ConnectionError):
        builder.run()
    assert builder.attempts == []


def test_off_topic_questions_are_not_accepted(tmp_path):
    builder = build(tmp_path, Script(topic_choice=0))
    assert not builder.run()
    assert "Wrong topic" in builder.attempts[0].verdict.failures[0]


def test_results_page_lists_rejected_attempts(tmp_path):
    builder = build(tmp_path, Script(solver("a*t**2")))
    builder.run()
    page = (builder.folder / "CONFIDENTIAL_results.html").read_text(encoding="utf-8")
    assert page.count("REJECT") == 4 and "not filled" in page


# ---- variety -------------------------------------------------------------------

def test_each_exam_stores_its_own_seed_and_resume_keeps_it(tmp_path):
    first = build(tmp_path, Script())
    first.run()
    seed = json.loads((first.folder / "config.json").read_text())["seed"]
    assert seed is not None and first.attempts[0].seed == seed + 1
    assert build(tmp_path, Script()).config.seed is None  # not opened yet
    resumed = build(tmp_path, Script())
    resumed.run()
    assert resumed.config.seed == seed
    with pytest.raises(ValueError, match="seed"):
        build(tmp_path, Script(), seed=seed + 1).run()
    other = build(tmp_path, Script(), exam_id="t2")
    other.run()
    assert other.config.seed != seed


def test_slots_on_one_topic_get_different_ideas():
    def ideas(slot, slots, attempts=1):
        return [brief(7, "Kinematics", IDEAS, DifficultyLevel.MEDIUM, slot, slots, n).idea
                for n in range(1, attempts + 1)]

    assert ideas(0, 3) == ideas(0, 3)  # the same seed gives the same brief
    first_tries = [ideas(k, 3)[0] for k in range(3)]
    assert len(set(map(str, first_tries))) == 3
    # Retries of one slot never take an idea another slot on the topic starts with.
    retries = {str(i) for k in range(3) for i in ideas(k, 3, attempts=2)}
    assert len(retries) == 6
    easy = {brief(7, "K", IDEAS, DifficultyLevel.EASY, 0, 1, n).shape for n in range(1, 30)}
    assert easy <= {"Ask for the result from the stated data.",
                    "State the final result and ask for one of the inputs instead (work backwards)."}
    assert brief(7, "K", [], DifficultyLevel.HARD, 0, 1, 1).idea is None


def test_planner_lists_ideas_once_and_the_author_writes_to_them(tmp_path):
    script = Script(solver("a*t**2"))
    topics = [dict(name="Quantum physics", scope="photoelectric effect, de Broglie wavelength")]
    sections = [dict(name="A", subject="physics", question_type="single_mcq", count=1,
                     difficulty="easy", marks=4, topics=topics)]
    builder = build(tmp_path, script, sections=sections)
    builder.run()
    plans = [p for kind, p in script.prompts if kind is TopicPlan]
    assert len(plans) == 1 and "photoelectric effect, de Broglie wavelength" in plans[0]
    saved = json.loads((builder.folder / "plan.json").read_text(encoding="utf-8"))
    assert len(saved["Quantum physics"]["ideas"]) == 6
    first, second = [p for kind, p in script.prompts if kind is AuthorDraft]
    idea = builder.attempts[0].brief.idea
    assert f"SITUATION: {idea.situation}" in first and f"METHOD: {idea.method}" in first
    assert "EARLIER DRAFTS" not in first
    assert "YOUR EARLIER DRAFTS" in second and QUESTIONS[0][:60] in second
    assert builder.attempts[1].brief.idea != idea

    resumed = build(tmp_path, script, sections=sections, max_attempts_per_question=3)
    resumed.run()
    assert len([p for kind, p in script.prompts if kind is TopicPlan]) == 1  # read from disk


def test_a_failed_plan_still_lets_the_author_write(tmp_path):
    class NoPlan(Script):
        def generate_structured(self, prompt, response_model):
            if response_model is TopicPlan:
                raise ValueError("bad json")
            return super().generate_structured(prompt, response_model)

    builder = build(tmp_path, NoPlan())
    assert builder.run()
    assert builder.attempts[0].brief.idea is None
    assert not (builder.folder / "plan.json").exists()


def test_late_attempts_alternate_free_choice_and_planned_ideas(tmp_path):
    class Copier(Script):
        def generate_structured(self, prompt, response_model):
            reply = super().generate_structured(prompt, response_model)
            if response_model is AuthorDraft:
                return reply.model_copy(update={"stem": EXAMPLE_STEMS[0]})
            return reply

    builder = build(tmp_path, Copier(), max_attempts_per_question=8)
    assert not builder.run()
    first = builder.attempts[0].slot_id
    planned = [a.brief.idea is not None for a in builder.attempts if a.slot_id == first]
    assert planned == [True, True, True, True, False, True, False, True]


def test_copies_of_prompt_examples_are_rejected(tmp_path):
    class Copier(Script):
        def generate_structured(self, prompt, response_model):
            reply = super().generate_structured(prompt, response_model)
            if response_model is AuthorDraft:
                return reply.model_copy(update={"stem": EXAMPLE_STEMS[0]})
            return reply

    script = Copier()
    builder = build(tmp_path, script)
    assert not builder.run()
    assert builder.attempts[0].copied == EXAMPLE_STEMS[0]
    assert any("Too similar" in f for f in builder.attempts[0].verdict.failures)
    assert 'It repeats: "A kettle' in [p for k, p in script.prompts if k is AuthorDraft][1]
    kettle = AuthorDraft(idea="x", stem="An iron uses 7 A at 230 V for 150 s. Energy?",
                         answer_unit="J", steps=[Step(name="e", expression="I*V*t")],
                         givens=[Given(name="I", value=7, unit="A"),
                                 Given(name="V", value=230, unit="V"),
                                 Given(name="t", value=150, unit="s")])
    assert copies_numbers(kettle, EXAMPLE_NUMBERS) and not copies_numbers(draft(), EXAMPLE_NUMBERS)


G = Constant(name="g", value=10, unit="m/s^2")


@pytest.mark.parametrize("givens, steps", [
    ([], ["sqrt(2*h/g)"]),
    ([], ["g = 9.8", "sqrt(2*h/g)"]),
    ([Given(name="g", value=9.8, unit="m/s^2")], ["sqrt(2*h/g)"]),
])
def test_unstated_constant_is_added_to_the_question(givens, steps):
    names = ["g", "t"] if len(steps) == 2 else ["t"]
    d = AuthorDraft(idea="x", stem="A ball is dropped from rest at 20 m. Find the time to land.",
                    answer_unit="s", givens=[Given(name="h", value=20, unit="m"), *givens],
                    steps=[Step(name=n, expression=e) for n, e in zip(names, steps)])
    fixed = apply_constants(d, [G])
    assert "Take g = 10 m/s^2" in fixed.stem
    assert author_defects(fixed) == [] and build_item(fixed, slot()).answer == "2 s"


def test_constant_is_left_alone_when_unused_or_already_stated():
    assert apply_constants(draft(), [G]) == draft()
    stated = AuthorDraft(
        idea="x", stem="A ball falls 20 m from rest with g = 9.8 m/s^2. Find the time.",
        answer_unit="s", steps=[Step(name="t", expression="sqrt(2*h/g)")],
        givens=[Given(name="h", value=20, unit="m"), Given(name="g", value=9.8, unit="m/s^2")])
    assert apply_constants(stated, [G]) == stated


def test_angle_answer_needs_a_unit():
    d = AuthorDraft(idea="x", stem="A disk turns at 3 rad/s for 4 s. Find the angle.",
                    answer_unit="", steps=[Step(name="q", expression="w*t")],
                    givens=[Given(name="w", value=3, unit="rad/s"), Given(name="t", value=4, unit="s")])
    with pytest.raises(CalcError, match="angle"):
        build_item(d, slot())


class BrokenOnce(Script):
    """The author and solvers first write a program that cannot run, then repair it."""

    def generate_structured(self, prompt, response_model):
        reply = super().generate_structured(prompt, response_model)
        if "could not be executed" in prompt or response_model not in (AuthorDraft, SolverDraft):
            return reply
        return reply.model_copy(update={"steps": [Step(name="s", expression="a*unknown")]})


def test_agents_can_repair_a_program_without_learning_the_key(tmp_path):
    script = BrokenOnce()
    builder = build(tmp_path, script)
    assert builder.run()
    repairs = [p for kind, p in script.prompts
               if kind is SolverDraft and "could not be executed" in p]
    assert repairs and all("unknown name" in p and "96" not in p for p in repairs)


def test_disagreement_is_never_sent_back_for_repair(tmp_path):
    script = Script(solver("a*t**2"))
    build(tmp_path, script).run()
    assert not any("could not be executed" in p for _, p in script.prompts)


def test_function_can_be_defined_before_it_is_integrated():
    d = AuthorDraft(
        idea="x", stem="Find the area under f(x) = 3x^2 - 2x + 1 from x = 0 to x = 3.",
        answer_unit="", givens=[Given(name=n, value=v) for n, v in
                                zip(("a", "b", "c", "lo", "hi"), (3, -2, 1, 0, 3))],
        steps=[Step(name="f", expression="a*x**2 + b*x + c"),
               Step(name="area", expression="integral(f, x, lo, hi)")])
    item = build_item(d, slot("numerical"))
    assert item.answer == "21" and "f = a*x**2 + b*x + c" in item.solution


@pytest.mark.parametrize("steps", [
    [("y", "2*t"), ("ans", "y + 1")],  # t never gets a value
    [("y", "y + 1"), ("ans", "y")],    # defined in terms of itself
    [("ans", "2*t")],
])
def test_undefined_symbols_are_still_refused(steps):
    with pytest.raises(CalcError):
        run_program([], [Step(name=n, expression=e) for n, e in steps])


def curve_question(steps, stem="Find the area under the curve f(x) = 3x^2 + 2x - 1 "
                                "from x = 0 to x = 3."):
    return AuthorDraft(
        idea="x", stem=stem, answer_unit="",
        givens=[Given(name=n, value=v) for n, v in
                zip(("a", "b", "c", "lo", "hi"), (3, 2, 1, 0, 3))],
        steps=[Step(name=f"s{i}", expression=e) for i, e in enumerate(steps)])


@pytest.mark.parametrize("steps, problem", [
    (["integral(a*x**2 + b*x - c, x, lo, hi)"], "below the x-axis"),
    (["a*x**2 + b*x - c", "integral(s0, x, lo, hi)"], "below the x-axis"),
    (["integral(abs(a*x**2 + b*x - c), x, lo, hi)"], "below the x-axis"),
    (["hi**3 + hi**2 - hi"], "integral()"),
])
def test_ambiguous_area_is_rejected(steps, problem):
    defects = author_defects(curve_question(steps))
    assert len(defects) == 1 and problem in defects[0]


def test_unambiguous_areas_and_plain_integrals_pass():
    crossing = ["integral(a*x**2 + b*x - c, x, lo, hi)"]
    assert author_defects(curve_question(["integral(a*x**2 + b*x + c, x, lo, hi)"])) == []
    assert author_defects(curve_question(["integral(a*x**2, x, lo, hi)"])) == []  # touches 0
    assert author_defects(curve_question(
        crossing, "Evaluate the integral of 3x^2 + 2x - 1 from x = 0 to x = 3.")) == []
    assert author_defects(curve_question(
        ["a*b"], "A rectangle has sides 3 m and 2 m. Points 1, 0 are marked. Find its area.")) == []


@pytest.mark.parametrize("steps, count", [
    (["a*b"], 1),
    (["a*b", "s0"], 1),                                # a copy adds nothing
    (["0", "a*b"], 1),                                 # nor does a bare value
    (["a**2", "s0/(2*b)"], 1),                         # nor does splitting one formula
    (["a + b", "a*b"], 1),                             # unused step
    (["a*x**2 + b", "integral(s0, x, lo, hi)"], 1),    # writing f(x) down
    (["a*b", "s0 - c", "s1/a"], 3),
    (["a/(a + b)", "1 - s0"], 2),
])
def test_only_real_linked_calculations_are_counted(steps, count):
    d = curve_question(steps)
    assert linked_calculations(d.givens, d.steps) == count


def test_question_too_simple_for_its_difficulty_is_rejected():
    assert author_defects(draft(), DifficultyLevel.EASY) == []
    assert "Too simple" in author_defects(draft(), DifficultyLevel.MEDIUM)[0]


def test_exam_from_older_rules_is_not_mixed_with_new_questions(tmp_path):
    first = build(tmp_path, Script())
    first.run()
    path = first.folder / "attempts.jsonl"
    path.write_text(path.read_text(encoding="utf-8").replace(POLICY_VERSION, "v5"),
                    encoding="utf-8")
    with pytest.raises(ValueError, match="older checking rules"):
        build(tmp_path, Script()).run()


def test_name_written_inside_an_expression_can_be_used_later():
    d = AuthorDraft(
        idea="x", stem="A ball is thrown up at 20 m/s with g = 10 m/s^2. Find the flight time.",
        answer_unit="s", givens=[Given(name="v", value=20, unit="m/s"),
                                 Given(name="g", value=10, unit="m/s^2")],
        steps=[Step(name="s1", expression="t_up = v/g"),
               Step(name="s2", expression="t_all = 2*t_up")])
    item = build_item(d, slot("numerical"))
    assert item.answer == "4 s" and item.solution[-2:] == ["t_up = v/g = 2 s",
                                                           "t_all = 2*t_up = 4 s"]


def test_written_name_never_replaces_another_value():
    with pytest.raises(CalcError):  # a name used before its own definition stays unknown
        run_program([], [Step(name="s1", expression="t = 2*t")])
    with pytest.raises(CalcError, match="twice"):
        run_program([], [Step(name="s1", expression="t = 2"), Step(name="s2", expression="t = 3")])
    names = run_program([Given(name="v", value=5)], [Step(name="s1", expression="v = 7*2"),
                                                    Step(name="s2", expression="v + 1")])
    assert names["s2"].magnitude == 6


def test_question_asking_for_two_results_is_rejected():
    assert author_defects(draft(stem=STEM[:-1] + ", then find its average speed."))


def test_unfinished_exam_keeps_its_verified_questions(tmp_path):
    builder = build(tmp_path, Script())
    builder.should_stop = lambda: bool(builder.accepted())  # stop after the first question
    assert not builder.run()
    partial = builder.folder / "INCOMPLETE_paper.html"
    text = partial.read_text(encoding="utf-8")
    assert "INCOMPLETE, NOT FOR USE (1 of 2 questions)" in text and "a*t" not in text
    assert "96 m" in (builder.folder / "CONFIDENTIAL_INCOMPLETE_solutions.html").read_text(
        encoding="utf-8")
    assert not (builder.folder / "paper.html").exists()
    builder.should_stop = lambda: False
    assert builder.run() and (builder.folder / "paper.html").exists() and not partial.exists()


def test_latex_is_rejected():
    assert author_defects(draft(stem=STEM + " Use $a$."))
    assert author_defects(draft(stem=STEM + " Use \\frac{1}{2}."))


# ---- fixes found by hand-checking demo-006 ----------------------------------------

def geometric(stem, ratio="sqrt(third/first)"):
    return AuthorDraft(
        idea="x", stem=stem, answer_unit="",
        givens=[Given(name="first", value=2, unit=""), Given(name="third", value=16, unit="")],
        steps=[Step(name="r", expression=ratio),
               Step(name="s5", expression="first*(r**5 - 1)/(r - 1)")])


def test_a_square_root_with_two_signs_is_two_answers_in_mathematics():
    stem = "A geometric sequence starts at 2 and its third term is 16. Find the sum of 5 terms."
    defects = author_defects(geometric(stem), subject=Subject.MATHEMATICS)
    assert defects and "Two answers" in defects[0]
    assert "Two answers" in author_defects(geometric(stem, "(third/first)**(1/2)"),
                                           subject=Subject.MATHEMATICS)[0]
    positive = stem.replace("A geometric", "A geometric sequence of positive terms")
    assert author_defects(geometric(positive), subject=Subject.MATHEMATICS) == []
    # A physical speed is a magnitude, and a sign that cancels changes nothing.
    assert author_defects(geometric(stem), subject=Subject.PHYSICS) == []
    squared = geometric(stem)
    squared.steps[1] = Step(name="s5", expression="first*r**2")
    assert author_defects(squared, subject=Subject.MATHEMATICS) == []


def test_fractions_in_the_question_count_as_stated_values():
    assert {0.5, 0.75} <= stem_numbers("Half... 1/2 of the tank and a ratio of 3 / 4")
    assert 0.5 not in stem_numbers("A car moves at 3 m/s for 8 s.")
    assert {0.5, 1 / 6} <= stem_numbers("A fair coin is tossed and a fair die is rolled.")
    assert {36, 52, 13} <= stem_numbers("Two dice are rolled and a card drawn from a deck of 52 cards.")
    assert 13 in stem_numbers("Three cards are drawn from a standard 52-card deck.")
    assert 13 not in stem_numbers("A deck chair costs 40 rupees.")
    stem = "A bag holds 3 red and 1 blue ball; 1/4 of the balls are blue. Find the blue count."
    assert not ungrounded(stem, [Given(name="share", value=0.25, unit="")], [])
    assert ungrounded(stem.replace("1/4", "a quarter of"), [Given(name="p", value=0.2, unit="")], [])


def test_steps_show_named_units():
    d = AuthorDraft(idea="x", stem="A 12 V battery drives 4 ohm. Find the power.",
                    answer_unit="W",
                    givens=[Given(name="V", value=12, unit="V"), Given(name="R", value=4, unit="ohm")],
                    steps=[Step(name="I", expression="V/R"), Step(name="P", expression="V*I")])
    assert "I = V/R = 3 A" in build_item(d, slot()).solution


def test_a_value_from_an_earlier_step_is_offered_before_a_multiple_of_the_key():
    d = AuthorDraft(idea="x", stem="A car at 4 m/s speeds up at 2 m/s^2 for 3 s. Final speed?",
                    answer_unit="m/s",
                    givens=[Given(name="u", value=4, unit="m/s"), Given(name="a", value=2, unit="m/s^2"),
                            Given(name="t", value=3, unit="s")],
                    steps=[Step(name="gain", expression="a*t"), Step(name="v", expression="u + gain")])
    assert "6 m/s" in build_item(d, slot()).options  # forgot the starting speed


@pytest.mark.parametrize("text", ["square units", "sq. units", "units^2", "unit²", "cubic units"])
def test_abstract_area_units_are_plain_numbers(text):
    from app.exam.calc import parse_unit
    assert parse_unit(text) == parse_unit("")


def test_standard_constants_are_printed_when_the_program_uses_them_undefined():
    from app.exam.checks import apply_standard_constants
    photon = AuthorDraft(idea="x", stem="Light of wavelength 500 nm. Find the photon energy.",
                         answer_unit="J", givens=[Given(name="lam", value=500, unit="nm")],
                         steps=[Step(name="E", expression="h*c/lam")])
    fixed = apply_standard_constants(photon, [])
    assert "h = 6.63e-34 J*s" in fixed.stem and "c = 3e+08 m/s" in fixed.stem
    assert not ungrounded(fixed.stem, fixed.givens, fixed.steps)
    assert abs(build_item(fixed, slot()).answer_value - 3.98e-19) < 1e-21
    # The author's own c (a specific heat) and the user's constants are never replaced.
    own = photon.model_copy(update={"givens": photon.givens + [Given(name="c", value=4200, unit="J/(kg*K)")]})
    assert "c = 3e+08" not in apply_standard_constants(own, []).stem
    assert "h = 6.63" not in apply_standard_constants(photon, [Constant(name="h", value=7e-34, unit="J*s")]).stem


@pytest.mark.parametrize("value, shown", [
    (3.978e-19, "3.98 × 10^-19"), (5e-7, "5.00 × 10^-7"), (0, "0"), (3.0000000001, "3"),
    (96, "96"), (0.5, "0.500"), (1234567, "1.23 × 10^6")])
def test_tiny_values_are_not_shown_as_zero(value, shown):
    from app.exam.checks import show
    assert show(value) == shown


@pytest.mark.parametrize("unit, scale, rest", [
    ("e-31 kg", 1e-31, "kg"), ("10^-34 J*s", 1e-34, "J*s"), ("× 10^8 m/s", 1e8, "m/s"),
    ("e-24 kg·m/s", 1e-24, "kg·m/s"), ("kg", 1.0, "kg"), ("eV", 1.0, "eV")])
def test_a_power_of_ten_written_in_the_unit_moves_into_the_value(unit, scale, rest):
    from app.exam.calc import split_scale
    found = split_scale(unit)
    assert math.isclose(found[0], scale) and found[1] == rest


def test_an_unstated_standard_constant_is_replaced_by_the_printed_one():
    from app.exam.checks import apply_standard_constants
    d = AuthorDraft(idea="x", stem="An electron is accelerated through 100 V. Find its speed.",
                    answer_unit="m/s",
                    givens=[Given(name="V", value=100, unit="V"),
                            Given(name="q_e", value=1.602, unit="e-19 C"),
                            Given(name="m_e", value=9.109e-31, unit="kg")],
                    steps=[Step(name="v", expression="sqrt(2*q_e*V/m_e)")])
    fixed = apply_standard_constants(d, [])
    assert "q_e = 1.6e-19 C" in fixed.stem and "m_e = 9.11e-31 kg" in fixed.stem
    assert not ungrounded(fixed.stem, fixed.givens, fixed.steps)


def test_python_keywords_can_be_used_as_names():
    from app.exam.calc import rename_keywords
    d = AuthorDraft(idea="x", stem="Light of wavelength 500 nm has 60 % yield. Find 1/lambda.",
                    answer_unit="1/m",
                    givens=[Given(name="lambda", value=500, unit="nm"),
                            Given(name="yield", value=60, unit="")],
                    steps=[Step(name="k", expression="yield / 60 / lambda")],
                    wrong_approaches=[{"mistake": "m", "expression": "lambda"}])
    fixed = rename_keywords(d)
    assert [g.name for g in fixed.givens] == ["lambda_", "yield_"]
    assert fixed.steps[0].expression == "yield_ / 60 / lambda_"
    assert build_item(fixed, slot("numerical")).answer == "2.00 × 10^6 1/m"


def test_formula_names_and_if_are_handled():
    from app.exam.calc import rename_keywords, run_program
    d = AuthorDraft(idea="x", stem="7.4 g of Ca(OH)2 (molar mass 74 g/mol) is used. Moles?",
                    answer_unit="mol",
                    givens=[Given(name="mass_Ca(OH)2", value=7.4, unit="g"),
                            Given(name="molar_mass_Ca(OH)2", value=74, unit="g/mol")],
                    steps=[Step(name="n", expression="mass_Ca(OH)2 / molar_mass_Ca(OH)2")])
    fixed = rename_keywords(d)
    assert fixed.givens[0].name == "mass_Ca_OH_2"
    assert build_item(fixed, slot("numerical")).answer == "0.100 mol"
    assert rename_keywords(draft()) == draft()  # sqrt(x), m*(a+b) are left alone
    with pytest.raises(CalcError, match="min"):
        run_program([Given(name="a", value=1, unit="mol"), Given(name="b", value=2, unit="mol")],
                    [Step(name="x", expression="if(a < b, 'a', 'b')")])


def test_units_as_textbooks_write_them():
    from app.exam.calc import parse_unit
    assert parse_unit("kmph") == parse_unit("km/h")  # not kilo-miles per hour
    assert parse_unit("AU") == parse_unit("astronomical_unit")  # not absorbance
    assert parse_unit("s-1") == parse_unit("1/s")
    assert parse_unit("Torr") == parse_unit("torr") and parse_unit("Kg") == parse_unit("kg")
    assert parse_unit("Nm") == parse_unit("N*m") and parse_unit("nm") == parse_unit("nanometer")
    for per_degree in ("J/g°C", "J/(g °C)", "J/(g·°C)", "J g^-1 °C^-1"):
        assert Quantity(1, parse_unit(per_degree)).to("J/(g*K)").magnitude == 1
    for celsius in ("°C", "degC", "Celsius"):
        with pytest.raises(CalcError, match="298.15 K"):
            parse_unit(celsius)


def test_logarithms_of_concentrations_and_ambiguous_log():
    from app.exam.calc import run_program
    ph = run_program([Given(name="c", value=0.01, unit="mol/L")],
                     [Step(name="pH", expression="-log10(c)")])["pH"]
    assert abs(ph.magnitude - 2) < 1e-12
    weak = run_program([Given(name="c", value=0.1, unit="M"), Given(name="Ka", value=1e-5, unit="mol/L")],
                       [Step(name="h", expression="sqrt(Ka*c)"), Step(name="pH", expression="-log10(h)")])
    assert abs(weak["pH"].magnitude - 3) < 1e-9
    with pytest.raises(CalcError, match="Ka and Kb in mol/L"):
        run_program([Given(name="c", value=0.1, unit="M"), Given(name="Ka", value=1e-5, unit="")],
                    [Step(name="h", expression="sqrt(Ka*c)"), Step(name="pH", expression="-log10(h)")])
    with pytest.raises(CalcError, match="log10"):
        run_program([Given(name="c", value=0.01, unit="")], [Step(name="p", expression="-log(c)")])


def test_values_stated_in_other_units_count_as_stated():
    stem = "A satellite orbits 2000 km above a planet of radius 6400 km at 25 °C."
    assert not ungrounded(stem, [Given(name="R", value=6.4e6, unit="m"),
                                 Given(name="h", value=2e6, unit="m"),
                                 Given(name="T", value=298.15, unit="K")], [])
    assert ungrounded(stem, [Given(name="M", value=6e24, unit="kg")], [])
    # The number must match with its unit: "10 kg" does not state g = 10 m/s^2.
    lift = "A 10 kg object is lifted 5 m with an acceleration of 2 m/s^2."
    assert ungrounded(lift, [Given(name="m", value=10, unit="kg"),
                             Given(name="g", value=10, unit="m/s^2")], [])[0].startswith("g =")
    # 25 °C is 298.15 K, never 25 K; a bare 25 still states 25 K.
    assert ungrounded("Water at 25 °C is heated.", [Given(name="T", value=25, unit="K")], [])
    assert not ungrounded("It rises by 25 in K.", [Given(name="dT", value=25, unit="K")], [])
    assert not ungrounded("Its velocity is 2t + 3 meters per second.",
                          [Given(name="a", value=2, unit="m/s^2")], [])
    assert not ungrounded("Burning releases 890 kJ per mole of methane.",
                          [Given(name="dH", value=890, unit="kJ/mol")], [])
    assert not ungrounded("Take R = 8.314 J/(mol*K).)",
                          [Given(name="R", value=8.314, unit="J/(mol*K)")], [])


def test_circular_steps_are_reported_clearly():
    from app.exam.calc import run_program
    givens = [Given(name="m", value=2, unit="kg"), Given(name="M", value=3, unit="kg"),
              Given(name="u", value=1.5, unit="m/s")]
    steps = [Step(name="vcm", expression="(m * v1) / (m + M)"),
             Step(name="v1", expression="2 * vcm - u"), Step(name="v2", expression="2 * vcm - v1")]
    with pytest.raises(CalcError, match="circle"):
        run_program(givens, steps)


def test_root_finds_whole_numbers_inside_comb():
    from app.exam.calc import run_program
    found = run_program([Given(name="c", value=35)],
                        [Step(name="n", expression="root(comb(n, 4) - c, n, 0, 50)")])
    assert found["n"].magnitude == 7
    with pytest.raises(CalcError, match="no whole n fits"):
        run_program([Given(name="c", value=12)],
                    [Step(name="n", expression="root(comb(n, 3) - c, n, 0, 50)")])


def test_a_function_of_one_quantity_counts_as_a_calculation():
    from app.exam.calc import linked_calculations
    from app.exam.checks import difficulty_defects
    givens = [Given(name="t_half", value=10, unit="min")]
    steps = [Step(name="k", expression="ln(2) / t_half"), Step(name="t", expression="ln(8) / k")]
    assert linked_calculations(givens, steps) == 2
    square = [Step(name="var", expression="sd ** 2")]
    assert linked_calculations([Given(name="sd", value=4)], square) == 0
    draft = AuthorDraft(idea="x", stem="A first-order reaction has a half-life of 10 min.",
                        givens=givens, steps=steps, answer_unit="min")
    assert not difficulty_defects(draft, DifficultyLevel.HARD)  # two real steps pass as hard


# ---- refilling empty slots -------------------------------------------------------

class Varied(Script):
    """A different question each time; the solvers disagree with the first few."""

    STEMS = QUESTIONS + [
        "A train pulls out of a station and gains speed uniformly at 3 m/s^2; "
        "what length of track does it cover in 8 s?",
    ]

    def __init__(self, failures=0, finds=None, **extra):
        super().__init__(**extra)
        self.failures, self.finds = failures, finds

    def generate_structured(self, prompt, response_model):
        reply = super().generate_structured(prompt, response_model)
        if response_model is AuthorDraft:
            return reply.model_copy(update={"stem": self.stems[self.written - 1]})
        if response_model is TopicReport and self.finds:
            listed = [line.split(".")[0] for line in prompt.splitlines()
                      if line.split(". ")[-1].startswith(self.finds + ":")]
            return TopicReport(reasoning="r", choice=int(listed[0]))
        if response_model is SolverDraft and self.written <= self.failures:
            return solver("a*t**2")
        return reply


def test_empty_slots_are_revisited_after_the_rest_of_the_paper(tmp_path):
    script = Varied(failures=2)
    script.stems = [QUESTIONS[0], QUESTIONS[1], QUESTIONS[0], Varied.STEMS[2]]
    builder = build(tmp_path, script, refill_rounds=1)
    assert builder.run()
    assert [a.slot_id for a in builder.attempts] == ["S1-Q001", "S1-Q001", "S1-Q002", "S1-Q001"]


def test_without_refill_rounds_the_paper_stays_incomplete(tmp_path):
    script = Varied(failures=2)
    script.stems = [QUESTIONS[0], QUESTIONS[1], QUESTIONS[0], Varied.STEMS[2]]
    builder = build(tmp_path, script, refill_rounds=0, topic_fallback=False)
    assert not builder.run()


def two_topics(count=1):
    return [dict(name="A", subject="physics", question_type="single_mcq", count=count,
                 difficulty="easy", marks=4,
                 topics=[dict(name="Kinematics", scope="motion"),
                         dict(name="Projectiles", scope="motion in two dimensions")])]


def test_a_slot_that_stays_empty_is_written_on_another_topic_of_its_section(tmp_path):
    # The topic check always finds Projectiles, so no Kinematics question can pass.
    script = Varied(finds="Projectiles")
    script.stems = Varied.STEMS
    builder = build(tmp_path, script, refill_rounds=0, sections=two_topics())
    assert builder.run()
    assert [a.topic for a in builder.attempts] == ["Kinematics", "Kinematics", "Projectiles"]
    report = json.loads((builder.folder / "report.json").read_text())
    assert report["topic_swaps"] == {"S1-Q001": {"planned": "Kinematics", "written": "Projectiles"}}
    # A rerun restores the swap from the record, so the final audit still passes.
    again = Varied(finds="Projectiles")
    assert build(tmp_path, again, refill_rounds=0, sections=two_topics()).run()
    assert again.prompts == []


def test_topic_fallback_can_be_turned_off(tmp_path):
    script = Varied(finds="Projectiles")
    script.stems = Varied.STEMS
    builder = build(tmp_path, script, refill_rounds=0, topic_fallback=False, sections=two_topics())
    assert not builder.run()
    assert {a.topic for a in builder.attempts} == {"Kinematics"}
