import pytest

from app.blueprint.engine import (
    BlueprintRule,
    build_question_specifications,
)
from app.schemas.models import (
    DifficultyLevel,
    QuestionType,
    Subject,
    Syllabus,
    SyllabusNode,
)


def make_syllabus() -> Syllabus:
    return Syllabus(
        syllabus_id="PHY-001",
        version="1.0",
        subject=Subject.PHYSICS,
        title="Physics",
        nodes=[
            SyllabusNode(
                node_id="PHY-001",
                canonical_name="Mechanics",
            ),
            SyllabusNode(
                node_id="PHY-001-001",
                parent_id="PHY-001",
                canonical_name="Kinematics",
            ),
            SyllabusNode(
                node_id="PHY-001-002",
                parent_id="PHY-001",
                canonical_name="Laws of Motion",
            ),
        ],
    )


def test_blueprint_creates_correct_number_of_specs():
    syllabus = make_syllabus()

    rules = [
        BlueprintRule(
            syllabus_node_id="PHY-001-001",
            question_count=3,
            question_type=QuestionType.SINGLE_MCQ,
            difficulty=DifficultyLevel.MEDIUM,
            cognitive_operation="application",
            marks=4,
            estimated_time_seconds=120,
        ),
        BlueprintRule(
            syllabus_node_id="PHY-001-002",
            question_count=2,
            question_type=QuestionType.NUMERICAL,
            difficulty=DifficultyLevel.HARD,
            cognitive_operation="analysis",
            marks=4,
            estimated_time_seconds=180,
        ),
    ]

    specs = build_question_specifications(syllabus, rules)

    assert len(specs) == 5
    assert specs[0].syllabus_node_ids == ["PHY-001-001"]
    assert specs[0].target_difficulty == 5.0
    assert specs[3].target_difficulty == 8.0


def test_blueprint_rejects_unknown_syllabus_node():
    syllabus = make_syllabus()

    rules = [
        BlueprintRule(
            syllabus_node_id="DOES-NOT-EXIST",
            question_count=1,
            question_type=QuestionType.SINGLE_MCQ,
            difficulty=DifficultyLevel.EASY,
            cognitive_operation="recall",
            marks=4,
            estimated_time_seconds=60,
        )
    ]

    with pytest.raises(ValueError, match="unknown syllabus node"):
        build_question_specifications(syllabus, rules)


def test_blueprint_rejects_non_positive_question_count():
    syllabus = make_syllabus()

    rules = [
        BlueprintRule(
            syllabus_node_id="PHY-001-001",
            question_count=0,
            question_type=QuestionType.SINGLE_MCQ,
            difficulty=DifficultyLevel.EASY,
            cognitive_operation="recall",
            marks=4,
            estimated_time_seconds=60,
        )
    ]

    with pytest.raises(ValueError, match="Question count must be positive"):
        build_question_specifications(syllabus, rules)
