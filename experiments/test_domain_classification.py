import time
from concurrent.futures import ThreadPoolExecutor

from app.decision.engine import VerificationFirewall
from app.generation.gemini_generator import CombinedGenerationAgent
from app.schemas.models import QuestionSpecification, QuestionType
from app.verification.solver import SolverAgent
from app.verification.solver_b import SolverBAgent


SYLLABUS_CONTEXT = """
Subject: Physics

Syllabus node:
PHY-001-001 — Kinematics

Coverage:
- One-dimensional motion
- Position and displacement
- Speed and velocity
- Relative motion
- Uniform motion
- Basic equations of motion

The question must remain within this syllabus scope.
"""


SPECIFICATION = QuestionSpecification(
    spec_id="SPEC-TEST-001",
    syllabus_node_ids=["PHY-001-001"],
    question_type=QuestionType.SINGLE_MCQ,
    cognitive_operation="apply",
    target_difficulty=5.0,
    estimated_time_seconds=60,
    marks=1.0,
)


def run_solver_a(candidate, classification):
    return SolverAgent().verify(
        question=candidate,
        classification=classification,
        syllabus_context=SYLLABUS_CONTEXT,
    )


def run_solver_b(candidate, classification):
    return SolverBAgent().verify(
        question=candidate,
        classification=classification,
        syllabus_context=SYLLABUS_CONTEXT,
    )


def main():
    total_started = time.perf_counter()

    print("=" * 70)
    print("VERIFICATION-FIRST AI EXAM COMPILER")
    print("INDEPENDENT VERIFICATION FIREWALL PIPELINE")
    print("=" * 70)

    # --------------------------------------------------------------
    # STEP 1 — GENERATION + CLASSIFICATION
    # --------------------------------------------------------------

    print("\n[1/3] GENERATION + CLASSIFICATION")

    generation_started = time.perf_counter()

    try:
        generator = CombinedGenerationAgent()

        candidate, classification = (
            generator.generate_and_classify(
                specification=SPECIFICATION,
                syllabus_context=SYLLABUS_CONTEXT,
            )
        )

    except Exception as exc:
        print(
            f"Generation failed: "
            f"{type(exc).__name__}: {exc}"
        )
        return

    generation_elapsed = (
        time.perf_counter() - generation_started
    )

    print(
        f"Completed in {generation_elapsed:.1f}s"
    )

    print("\nQuestion:")
    print(candidate.stem)

    print("\nOptions:")

    for index, option in enumerate(
        candidate.options,
        start=1,
    ):
        print(f"{index}. {option}")

    print(
        f"\nGenerator proposed answer: "
        f"{candidate.proposed_answer}"
    )

    print(
        f"\nClassification: "
        f"{classification.domain.value} / "
        f"{classification.subdomain} / "
        f"{classification.problem_type}"
    )

    # --------------------------------------------------------------
    # STEP 2 — INDEPENDENT VERIFICATION
    # --------------------------------------------------------------

    print(
        "\n[2/3] INDEPENDENT VERIFICATION"
    )

    verification_started = time.perf_counter()

    print(
        "Running Solver A and Solver B independently..."
    )

    result_a = None
    result_b = None

    with ThreadPoolExecutor(max_workers=2) as executor:

        future_a = executor.submit(
            run_solver_a,
            candidate,
            classification,
        )

        future_b = executor.submit(
            run_solver_b,
            candidate,
            classification,
        )

        try:
            result_a = future_a.result()
        except Exception as exc:
            print(
                f"\nSolver A failed: "
                f"{type(exc).__name__}: {exc}"
            )

        try:
            result_b = future_b.result()
        except Exception as exc:
            print(
                f"\nSolver B failed: "
                f"{type(exc).__name__}: {exc}"
            )

    verification_elapsed = (
        time.perf_counter() - verification_started
    )

    print(
        f"\nVerification completed in "
        f"{verification_elapsed:.1f}s"
    )

    if result_a is not None:
        print("\n--- SOLVER A ---")
        print(
            f"Answer: "
            f"{result_a.solver.selected_answer}"
        )
        print(
            f"Confidence: "
            f"{result_a.solver.confidence}"
        )
        print(
            f"Solvable: "
            f"{result_a.solver.solvable}"
        )
        print(
            f"Ambiguity: "
            f"{result_a.ambiguity.status}"
        )
        print(
            f"Uniquely solvable: "
            f"{result_a.ambiguity.uniquely_solvable}"
        )
        print(
            f"Syllabus: "
            f"{result_a.syllabus.status}"
        )
        print(
            f"Aligned: "
            f"{result_a.syllabus.aligned}"
        )
    else:
        print("\n--- SOLVER A ---")
        print("No verification evidence.")

    if result_b is not None:
        print("\n--- SOLVER B ---")
        print(
            f"Answer: "
            f"{result_b.solver.selected_answer}"
        )
        print(
            f"Confidence: "
            f"{result_b.solver.confidence}"
        )
        print(
            f"Solvable: "
            f"{result_b.solver.solvable}"
        )
        print(
            f"Ambiguity: "
            f"{result_b.ambiguity.status}"
        )
        print(
            f"Uniquely solvable: "
            f"{result_b.ambiguity.uniquely_solvable}"
        )
        print(
            f"Syllabus: "
            f"{result_b.syllabus.status}"
        )
        print(
            f"Aligned: "
            f"{result_b.syllabus.aligned}"
        )
    else:
        print("\n--- SOLVER B ---")
        print("No verification evidence.")

    # --------------------------------------------------------------
    # STEP 3 — VERIFICATION FIREWALL
    # --------------------------------------------------------------

    print(
        "\n[3/3] VERIFICATION FIREWALL"
    )

    firewall = VerificationFirewall()

    decision_result = firewall.decide(
        result_a=result_a,
        result_b=result_b,
    )

    print(
        f"\nFirewall: "
        f"{firewall.name}"
    )

    print(
        f"Version: "
        f"{firewall.version}"
    )

    print(
        "\nFINAL DECISION:"
    )

    print(
        f">>> {decision_result.decision.value.upper()} <<<"
    )

    if decision_result.reasons:
        print("\nPassing evidence:")

        for reason in decision_result.reasons:
            print(f"+ {reason}")

    if decision_result.critical_failures:
        print("\nCritical failures:")

        for failure in decision_result.critical_failures:
            print(f"- {failure}")

    total_elapsed = (
        time.perf_counter() - total_started
    )

    print("\n")
    print("=" * 70)
    print("FINAL VERIFICATION SUMMARY")
    print("=" * 70)

    print(
        f"Solver A answer:       "
        f"{result_a.solver.selected_answer if result_a else 'NO EVIDENCE'}"
    )

    print(
        f"Solver B answer:       "
        f"{result_b.solver.selected_answer if result_b else 'NO EVIDENCE'}"
    )

    print(
        f"Solver A solvable:     "
        f"{result_a.solver.solvable if result_a else 'UNKNOWN'}"
    )

    print(
        f"Solver B solvable:     "
        f"{result_b.solver.solvable if result_b else 'UNKNOWN'}"
    )

    print(
        f"Agent A ambiguity:     "
        f"{result_a.ambiguity.status if result_a else 'UNKNOWN'}"
    )

    print(
        f"Agent B ambiguity:     "
        f"{result_b.ambiguity.status if result_b else 'UNKNOWN'}"
    )

    print(
        f"Agent A syllabus:      "
        f"{result_a.syllabus.status if result_a else 'UNKNOWN'}"
    )

    print(
        f"Agent B syllabus:      "
        f"{result_b.syllabus.status if result_b else 'UNKNOWN'}"
    )

    print(
        f"\nFINAL FIREWALL DECISION: "
        f"{decision_result.decision.value.upper()}"
    )

    print(
        f"\nTotal runtime: "
        f"{total_elapsed:.1f}s"
    )

    print("=" * 70)


if __name__ == "__main__":
    main()
