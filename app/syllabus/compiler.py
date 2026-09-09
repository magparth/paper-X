from app.schemas.models import Syllabus, SyllabusNode, Subject


def compile_syllabus(
    syllabus_id: str,
    version: str,
    subject: Subject,
    title: str,
    raw_topics: list[dict],
) -> Syllabus:
    """
    Convert a simple raw syllabus hierarchy into our normalized Syllabus model.

    Expected raw_topics format:

    [
        {
            "name": "Mechanics",
            "children": [
                {"name": "Kinematics"},
                {"name": "Laws of Motion"}
            ]
        }
    ]
    """

    nodes: list[SyllabusNode] = []

    for chapter_index, chapter in enumerate(raw_topics, start=1):
        chapter_id = f"{subject.value.upper()[:3]}-{chapter_index:03d}"

        nodes.append(
            SyllabusNode(
                node_id=chapter_id,
                canonical_name=chapter["name"],
                parent_id=None,
            )
        )

        for topic_index, topic in enumerate(
            chapter.get("children", []),
            start=1,
        ):
            topic_id = f"{chapter_id}-{topic_index:03d}"

            nodes.append(
                SyllabusNode(
                    node_id=topic_id,
                    canonical_name=topic["name"],
                    parent_id=chapter_id,
                )
            )

    return Syllabus(
        syllabus_id=syllabus_id,
        version=version,
        subject=subject,
        title=title,
        nodes=nodes,
    )
