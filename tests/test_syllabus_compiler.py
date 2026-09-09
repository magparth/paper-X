from app.schemas.models import Subject
from app.syllabus.compiler import compile_syllabus


def test_compile_syllabus_creates_hierarchy():
    syllabus = compile_syllabus(
        syllabus_id="PHY-001",
        version="1.0",
        subject=Subject.PHYSICS,
        title="Physics Syllabus",
        raw_topics=[
            {
                "name": "Mechanics",
                "children": [
                    {"name": "Kinematics"},
                    {"name": "Laws of Motion"},
                ],
            },
            {
                "name": "Electromagnetism",
                "children": [
                    {"name": "Electrostatics"},
                ],
            },
        ],
    )

    assert len(syllabus.nodes) == 5

    mechanics = syllabus.nodes[0]
    kinematics = syllabus.nodes[1]

    assert mechanics.canonical_name == "Mechanics"
    assert mechanics.parent_id is None

    assert kinematics.canonical_name == "Kinematics"
    assert kinematics.parent_id == mechanics.node_id


def test_compile_syllabus_without_children():
    syllabus = compile_syllabus(
        syllabus_id="MATH-001",
        version="1.0",
        subject=Subject.MATHEMATICS,
        title="Mathematics Syllabus",
        raw_topics=[
            {
                "name": "Algebra",
            }
        ],
    )

    assert len(syllabus.nodes) == 1
    assert syllabus.nodes[0].canonical_name == "Algebra"
