from app.schemas.verification import (
    AmbiguityCheckResult,
    Domain,
    GenerationClassificationResponse,
    ProblemClassification,
    SyllabusCheckResult,
    VerificationAgentResult,
    SolverResult,
)


def test_generation_classification_response():
    classification = ProblemClassification(
        domain=Domain.PHYSICS,
        subdomain="kinematics",
        problem_type="constant acceleration",
        confidence=0.95,
        reasoning_summary="The question concerns one-dimensional motion.",
        required_verification_agents=[],
    )

    result = GenerationClassificationResponse(
        stem="A particle moves with constant acceleration.",
        options=["A", "B", "C", "D"],
        proposed_answer="C",
        generated_solution="Using the kinematic equation gives the result.",
        syllabus_node_ids=["PHY-001-001"],
        question_type="single_mcq",
        target_difficulty=5.0,
        estimated_time_seconds=120,
        classification=classification,
    )

    assert result.proposed_answer == "C"
    assert result.classification.domain == Domain.PHYSICS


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
        evidence=["The question tests constant-acceleration kinematics."],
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
