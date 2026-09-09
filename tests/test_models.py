from app.schemas.models import (
    CandidateQuestion,
    QuestionSpecification,
    QuestionType,
    Subject,
    Syllabus,
    SyllabusNode,
)


def test_syllabus_node_creation():
    node = SyllabusNode(
        node_id="PHY-MECH",
        canonical_name="Mechanics",
        allowed_question_types=[QuestionType.SINGLE_MCQ],
    )

    assert node.node_id == "PHY-MECH"
    assert node.canonical_name == "Mechanics"


def test_syllabus_creation():
    syllabus = Syllabus(
        syllabus_id="PHY-001",
        version="1.0",
        subject=Subject.PHYSICS,
        title="Physics Syllabus",
    )

    assert syllabus.subject == Subject.PHYSICS


def test_question_specification():
    spec = QuestionSpecification(
        spec_id="SPEC-001",
        syllabus_node_ids=["PHY-MECH"],
        question_type=QuestionType.SINGLE_MCQ,
        cognitive_operation="application",
        target_difficulty=7.0,
        estimated_time_seconds=120,
        marks=4,
    )

    assert spec.target_difficulty == 7.0


def test_candidate_question():
    question = CandidateQuestion(
    question_id="Q-001",
    syllabus_node_ids=["PHY-MECH"],
    question_type=QuestionType.SINGLE_MCQ,
    stem="A particle moves in a circle...",
    options=["A", "B", "C", "D"],
    proposed_answer="B",
    target_difficulty=7.0,
    generation_model="test-model",
    generation_prompt_version="v1",
)

    assert question.proposed_answer == "B"
