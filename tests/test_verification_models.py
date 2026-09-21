from app.schemas.verification import (
    AmbiguityCheckResult,
    Domain,
    ProblemClassification,
    SolverResult,
    SyllabusCheckResult,
    VerificationAgentResult,
    VerificationAgentType,
    VerificationPlan,
)


def test_problem_classification():
    classification = ProblemClassification(
        domain=Domain.PHYSICS,
        subdomain="mechanics",
        problem_type="kinematics",
        confidence=0.95,
        reasoning_summary="The question concerns motion under acceleration.",
        required_verification_agents=[
            VerificationAgentType.SOLVER,
            VerificationAgentType.NUMERICAL_CHECKER,
            VerificationAgentType.UNIT_CHECKER,
            VerificationAgentType.AMBIGUITY_CHECKER,
        ],
    )

    assert classification.domain == Domain.PHYSICS
    assert classification.confidence == 0.95
    assert VerificationAgentType.SOLVER in classification.required_verification_agents


def test_verification_plan():
    classification = ProblemClassification(
        domain=Domain.MATHEMATICS,
        subdomain="algebra",
        problem_type="quadratic_equation",
        confidence=0.9,
        reasoning_summary="The question requires solving a quadratic.",
        required_verification_agents=[
            VerificationAgentType.SOLVER,
            VerificationAgentType.AMBIGUITY_CHECKER,
        ],
    )

    plan = VerificationPlan(
        classification=classification,
        agent_sequence=classification.required_verification_agents,
        requires_deterministic_check=False,
        can_abstain=True,
    )

    assert plan.classification.domain == Domain.MATHEMATICS
    assert VerificationAgentType.SOLVER in plan.agent_sequence
    assert plan.can_abstain is True


def test_solver_result():
    result = SolverResult(
        selected_answer="C",
        reasoning_summary="Independent solution gives option C.",
        confidence=0.95,
        assumptions=[],
        solvable=True,
    )

    assert result.selected_answer == "C"
    assert result.solvable is True


def test_verification_agent_result():
    solver = SolverResult(
        selected_answer="C",
        reasoning_summary="Independent calculation gives option C.",
        confidence=0.95,
        assumptions=[],
        solvable=True,
    )

    ambiguity = AmbiguityCheckResult(
        status="pass",
        confidence=0.95,
        reasoning_summary="The question has a unique interpretation.",
        evidence=["The supplied conditions determine a unique result."],
        alternative_interpretations=[],
        uniquely_solvable=True,
    )

    syllabus = SyllabusCheckResult(
        status="pass",
        confidence=0.95,
        reasoning_summary="The question matches the assigned syllabus concept.",
        evidence=["The question tests the assigned concept."],
        aligned=True,
        mismatched_concepts=[],
    )

    result = VerificationAgentResult(
        solver=solver,
        ambiguity=ambiguity,
        syllabus=syllabus,
    )

    assert result.solver.selected_answer == "C"
    assert result.ambiguity.uniquely_solvable is True
    assert result.syllabus.aligned is True


def test_solver_result_rejects_blank_answer_evidence():
    with pytest.raises(ValidationError, match="selected_answer"):
        SolverResult(
            selected_answer="   ",
            reasoning_summary="A calculation was completed.",
            confidence=0.95,
        )


def test_semantic_check_rejects_missing_or_blank_evidence():
    with pytest.raises(ValidationError):
        AmbiguityCheckResult(
            status="pass",
            confidence=0.95,
            reasoning_summary="The question is uniquely solvable.",
            evidence=[],
            uniquely_solvable=True,
        )

    with pytest.raises(ValidationError, match="evidence entries"):
        SyllabusCheckResult(
            status="pass",
            confidence=0.95,
            reasoning_summary="The question matches the syllabus.",
            evidence=["  "],
            aligned=True,
        )
import pytest
from pydantic import ValidationError
