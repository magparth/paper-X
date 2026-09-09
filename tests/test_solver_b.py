from app.schemas.verification import SolverResult


def test_solver_b_result_uses_same_verification_schema():
    result = SolverResult(
        selected_answer="C",
        reasoning_summary=(
            "The independent calculation gives the value represented "
            "by option C, and the supplied information is sufficient."
        ),
        confidence=0.95,
        assumptions=[],
        solvable=True,
    )

    assert result.selected_answer == "C"
    assert result.solvable is True
    assert 0.0 <= result.confidence <= 1.0


def test_solver_b_can_report_multiple_or_invalid_options():
    result = SolverResult(
        selected_answer="Multiple valid options",
        reasoning_summary=(
            "More than one option satisfies the conditions, so the "
            "question does not have a unique single-answer response."
        ),
        confidence=0.90,
        assumptions=[],
        solvable=False,
    )

    assert result.solvable is False
    assert result.selected_answer == "Multiple valid options"
