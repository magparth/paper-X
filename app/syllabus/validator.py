from app.schemas.models import Syllabus


def validate_syllabus(syllabus: Syllabus) -> list[str]:
    """
    Validate the structural integrity of a normalized syllabus.

    Returns an empty list when the syllabus is valid.
    Otherwise returns human-readable validation errors.
    """

    errors: list[str] = []

    node_ids = [node.node_id for node in syllabus.nodes]
    node_id_set = set(node_ids)

    # Check duplicate IDs
    if len(node_ids) != len(node_id_set):
        errors.append("Duplicate node_id detected.")

    for node in syllabus.nodes:
        # Check empty names
        if not node.canonical_name.strip():
            errors.append(
                f"Node '{node.node_id}' has an empty canonical_name."
            )

        # Check parent exists
        if node.parent_id is not None:
            if node.parent_id not in node_id_set:
                errors.append(
                    f"Node '{node.node_id}' references missing "
                    f"parent '{node.parent_id}'."
                )

            # Check self-parenting
            if node.parent_id == node.node_id:
                errors.append(
                    f"Node '{node.node_id}' cannot be its own parent."
                )

    return errors
