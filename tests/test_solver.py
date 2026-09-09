from app.schemas.verification import SolverResult


def test_solver_result_accepts_valid_solution():
    result = SolverResult(
        selected_answer="150 m",
        reasoning_summary=(
            "The body accelerates and then decelerates to rest. "
            "Using the final-rest condition gives the phase durations, "
            "after which the two distances can be summed."
        ),
        confidence=0.95,
        assumptions=[],
        solvable=True,
    )

    assert result.selected_answer == "150 m"
    assert result.solvable is True
    assert 0.0 <= result.confidence <= 1.0


def test_solver_result_can_represent_unsolvable_question():
    result = SolverResult(
        selected_answer="No unique answer",
        reasoning_summary=(
            "The supplied information is insufficient to determine "
            "a unique result."
        ),
        confidence=0.85,
        assumptions=[],
        solvable=False,
    )

    assert result.solvable is False
    assert result.selected_answer == "No unique answer"