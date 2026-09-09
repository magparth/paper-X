from app.schemas.models import Subject, Syllabus, SyllabusNode
from app.syllabus.validator import validate_syllabus


def test_valid_syllabus_has_no_errors():
    syllabus = Syllabus(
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
        ],
    )

    assert validate_syllabus(syllabus) == []


def test_missing_parent_is_detected():
    syllabus = Syllabus(
        syllabus_id="PHY-001",
        version="1.0",
        subject=Subject.PHYSICS,
        title="Physics",
        nodes=[
            SyllabusNode(
                node_id="PHY-001-001",
                parent_id="DOES-NOT-EXIST",
                canonical_name="Kinematics",
            ),
        ],
    )

    errors = validate_syllabus(syllabus)

    assert len(errors) == 1
    assert "missing parent" in errors[0]


def test_self_parent_is_detected():
    syllabus = Syllabus(
        syllabus_id="PHY-001",
        version="1.0",
        subject=Subject.PHYSICS,
        title="Physics",
        nodes=[
            SyllabusNode(
                node_id="PHY-001",
                parent_id="PHY-001",
                canonical_name="Mechanics",
            ),
        ],
    )

    errors = validate_syllabus(syllabus)

    assert any("own parent" in error for error in errors)


def test_empty_name_is_detected():
    syllabus = Syllabus(
        syllabus_id="PHY-001",
        version="1.0",
        subject=Subject.PHYSICS,
        title="Physics",
        nodes=[
            SyllabusNode(
                node_id="PHY-001",
                canonical_name="   ",
            ),
        ],
    )

    errors = validate_syllabus(syllabus)

    assert any("empty canonical_name" in error for error in errors)
