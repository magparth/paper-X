from dataclasses import dataclass

from app.schemas.models import (
    DifficultyLevel,
    QuestionSpecification,
    QuestionType,
    Syllabus,
)


@dataclass
class BlueprintRule:
    syllabus_node_id: str
    question_count: int
    question_type: QuestionType
    difficulty: DifficultyLevel
    cognitive_operation: str
    marks: float
    estimated_time_seconds: int


def build_question_specifications(
    syllabus: Syllabus,
    rules: list[BlueprintRule],
) -> list[QuestionSpecification]:
    """
    Convert blueprint rules into explicit question specifications.

    The blueprint engine does not generate question content.
    It only defines what questions the generation stage must produce.
    """

    syllabus_node_ids = {node.node_id for node in syllabus.nodes}

    specifications: list[QuestionSpecification] = []

    for rule_index, rule in enumerate(rules, start=1):
        if rule.syllabus_node_id not in syllabus_node_ids:
            raise ValueError(
                f"Blueprint references unknown syllabus node "
                f"'{rule.syllabus_node_id}'."
            )

        if rule.question_count <= 0:
            raise ValueError(
                f"Question count must be positive for "
                f"'{rule.syllabus_node_id}'."
            )

        for question_index in range(1, rule.question_count + 1):
            spec_id = (
                f"SPEC-{rule_index:03d}-{question_index:03d}"
            )

            specifications.append(
                QuestionSpecification(
                    spec_id=spec_id,
                    syllabus_node_ids=[rule.syllabus_node_id],
                    question_type=rule.question_type,
                    cognitive_operation=rule.cognitive_operation,
                    target_difficulty={
                        DifficultyLevel.EASY: 3.0,
                        DifficultyLevel.MEDIUM: 5.0,
                        DifficultyLevel.HARD: 8.0,
                    }[rule.difficulty],
                    estimated_time_seconds=rule.estimated_time_seconds,
                    marks=rule.marks,
                )
            )

    return specifications
