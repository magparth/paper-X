from app.decision.engine import VerificationFirewall
from app.schemas.models import Decision
from app.schemas.verification import (
    AmbiguityCheckResult,
    ProblemClassification,
    SemanticCheckResult,
    SolverResult,
    SyllabusCheckResult,
    VerificationAgentResult,
)


def make_result(
    answer="A",
    solvable=True,
    ambiguity_status="pass",
    uniquely_solvable=True,
    syllabus_status="pass",
    aligned=True,
):
    return VerificationAgentResult(
        solver=SolverResult(
            selected_answer=answer,
            reasoning_summary="Independent solution completed.",
            confidence=0.95,
            solvable=solvable,
        ),
        ambiguity=AmbiguityCheckResult(
            status=ambiguity_status,
            confidence=0.95,
            reasoning_summary="Ambiguity check completed.",
            uniquely_solvable=uniquely_solvable,
        ),
        syllabus=SyllabusCheckResult(
            status=syllabus_status,
            confidence=0.95,
            reasoning_summary="Syllabus check completed.",
            aligned=aligned,
        ),
    )


def test_missing_agent_a_abstains():
    firewall = VerificationFirewall()

    result = firewall.decide(
        result_a=None,
        result_b=make_result(),
    )

    assert result.decision == Decision.ABSTAIN


def test_missing_agent_b_abstains():
    firewall = VerificationFirewall()

    result = firewall.decide(
        result_a=make_result(),
        result_b=None,
    )

    assert result.decision == Decision.ABSTAIN


def test_solver_disagreement_rejects():
    firewall = VerificationFirewall()

    result = firewall.decide(
        result_a=make_result(answer="A"),
        result_b=make_result(answer="B"),
    )

    assert result.decision == Decision.REJECT
    assert any(
        "disagree" in failure.lower()
        for failure in result.critical_failures
    )


def test_agent_a_unsolvable_rejects():
    firewall = VerificationFirewall()

    result = firewall.decide(
        result_a=make_result(solvable=False),
        result_b=make_result(),
    )

    assert result.decision == Decision.REJECT


def test_agent_b_unsolvable_rejects():
    firewall = VerificationFirewall()

    result = firewall.decide(
        result_a=make_result(),
        result_b=make_result(solvable=False),
    )

    assert result.decision == Decision.REJECT


def test_agent_a_ambiguity_failure_rejects():
    firewall = VerificationFirewall()

    result = firewall.decide(
        result_a=make_result(
            ambiguity_status="fail",
            uniquely_solvable=False,
        ),
        result_b=make_result(),
    )

    assert result.decision == Decision.REJECT


def test_agent_b_ambiguity_failure_rejects():
    firewall = VerificationFirewall()

    result = firewall.decide(
        result_a=make_result(),
        result_b=make_result(
            ambiguity_status="fail",
            uniquely_solvable=False,
        ),
    )

    assert result.decision == Decision.REJECT


def test_agent_a_syllabus_failure_rejects():
    firewall = VerificationFirewall()

    result = firewall.decide(
        result_a=make_result(
            syllabus_status="fail",
            aligned=False,
        ),
        result_b=make_result(),
    )

    assert result.decision == Decision.REJECT


def test_agent_b_syllabus_failure_rejects():
    firewall = VerificationFirewall()

    result = firewall.decide(
        result_a=make_result(),
        result_b=make_result(
            syllabus_status="fail",
            aligned=False,
        ),
    )

    assert result.decision == Decision.REJECT


def test_unknown_ambiguity_status_abstains():
    firewall = VerificationFirewall()

    result = firewall.decide(
        result_a=make_result(
            ambiguity_status="unknown"
        ),
        result_b=make_result(),
    )

    assert result.decision == Decision.ABSTAIN


def test_unknown_syllabus_status_abstains():
    firewall = VerificationFirewall()

    result = firewall.decide(
        result_a=make_result(
            syllabus_status="unknown"
        ),
        result_b=make_result(),
    )

    assert result.decision == Decision.ABSTAIN


def test_empty_answer_abstains():
    firewall = VerificationFirewall()

    result = firewall.decide(
        result_a=make_result(answer=""),
        result_b=make_result(answer=""),
    )

    assert result.decision == Decision.ABSTAIN


def test_all_required_evidence_passes_accept():
    firewall = VerificationFirewall()

    result = firewall.decide(
        result_a=make_result(answer="A"),
        result_b=make_result(answer="A"),
    )

    assert result.decision == Decision.ACCEPT
    assert result.critical_failures == []
    assert any(
        "all required" in reason.lower()
        for reason in result.reasons
    )
