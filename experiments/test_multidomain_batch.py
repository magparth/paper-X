import time
from concurrent.futures import ThreadPoolExecutor

from app.audit import AuditRecord, JsonAuditStore
from app.decision.engine import VerificationFirewall
from app.generation.gemini_generator import CombinedGenerationAgent
from app.schemas.models import (
    DifficultyLevel,
    QuestionSpecification,
    QuestionType,
)
from app.verification.solver import SolverAgent
from app.verification.solver_b import SolverBAgent


QUESTIONS = [
    {
        "number": 1,
        "domain": "physics",
        "syllabus_context": """
Subject: Physics

Syllabus:
- Mechanics
  - Kinematics
  - Motion in one dimension
  - Relative motion

The question must remain within this syllabus scope.
""",
        "node_id": "PHY-001",
        "cognitive_operation": "apply",
    },
    {
        "number": 2,
        "domain": "physics",
        "syllabus_context": """
Subject: Physics

Syllabus:
- Mechanics
  - Newton's laws
  - Friction
  - Force and acceleration

The question must remain within this syllabus scope.
""",
        "node_id": "PHY-002",
        "cognitive_operation": "apply",
    },
    {
        "number": 3,
        "domain": "chemistry",
        "syllabus_context": """
Subject: Chemistry

Syllabus:
- Physical Chemistry
  - Mole concept
  - Stoichiometry
  - Molar mass
  - Chemical calculations

The question must remain within this syllabus scope.
""",
        "node_id": "CHEM-001",
        "cognitive_operation": "apply",
    },
    {
        "number": 4,
        "domain": "chemistry",
        "syllabus_context": """
Subject: Chemistry

Syllabus:
- Atomic Structure
  - Electronic configuration
  - Quantum numbers
  - Atomic orbitals

The question must remain within this syllabus scope.
""",
        "node_id": "CHEM-002",
        "cognitive_operation": "apply",
    },
    {
        "number": 5,
        "domain": "biology",
        "syllabus_context": """
Subject: Biology

Syllabus:
- Cell Biology
  - Cell structure
  - Cell organelles
  - Functions of organelles

The question must remain within this syllabus scope.
""",
        "node_id": "BIO-001",
        "cognitive_operation": "understand",
    },
    {
        "number": 6,
        "domain": "biology",
        "syllabus_context": """
Subject: Biology

Syllabus:
- Genetics
  - Mendelian inheritance
  - Monohybrid crosses
  - Probability of inheritance

The question must remain within this syllabus scope.
""",
        "node_id": "BIO-002",
        "cognitive_operation": "apply",
    },
]


def build_question_specification(item):
    return QuestionSpecification(
        spec_id=f"SPEC-BATCH-{item['number']:03d}",
        syllabus_node_ids=[item["node_id"]],
        question_type=QuestionType.SINGLE_MCQ,
        cognitive_operation=item["cognitive_operation"],
        target_difficulty=5.0,
        estimated_time_seconds=120,
        marks=4.0,
    )


def run_solver_a(
    candidate,
    classification,
    syllabus_context,
    agent=None,
):
    agent = agent or SolverAgent()
    return agent.verify(
        question=candidate,
        classification=classification,
        syllabus_context=syllabus_context,
    )


def run_solver_b(
    candidate,
    classification,
    syllabus_context,
    agent=None,
):
    agent = agent or SolverBAgent()
    return agent.verify(
        question=candidate,
        classification=classification,
        syllabus_context=syllabus_context,
    )


def run_one_question(
    item,
    audit_store: JsonAuditStore | None = None,
):
    number = item["number"]
    domain = item["domain"]
    syllabus_context = item["syllabus_context"]
    audit_store = audit_store or JsonAuditStore()

    started = time.perf_counter()

    print()
    print("=" * 70)
    print(
        f"QUESTION {number} — {domain.upper()}"
    )
    print("=" * 70)

    # ---------------------------------------------------------
    # STEP 1 — GENERATION + CLASSIFICATION
    # ---------------------------------------------------------

    print()
    print("[1/3] GENERATION + CLASSIFICATION")

    try:
        specification = build_question_specification(
            item
        )

        generator = CombinedGenerationAgent()

        candidate, classification = (
            generator.generate_and_classify(
                specification=specification,
                syllabus_context=syllabus_context,
            )
        )

    except Exception as exc:
        elapsed = time.perf_counter() - started
        firewall = VerificationFirewall()
        audit_record = AuditRecord(
            syllabus_context=syllabus_context,
            firewall_name=firewall.name,
            firewall_version=firewall.version,
            decision="abstain",
            reasons=["Candidate generation failed."],
            generation_error=(
                f"{type(exc).__name__}: {exc}"
            ),
            runtime_seconds=elapsed,
        )
        audit_path = audit_store.write(audit_record)

        print()
        print(
            f"GENERATION FAILED: "
            f"{type(exc).__name__}: {exc}"
        )

        print(
            "\nDECISION: ABSTAIN"
        )
        print(f"AUDIT RECORD: {audit_path}")

        return {
            "number": number,
            "domain": domain,
            "decision": "abstain",
            "reason": "generation_failed",
            "runtime": elapsed,
        }

    print()
    print("QUESTION:")
    print(candidate.stem)

    print()
    print("OPTIONS:")

    for index, option in enumerate(
        candidate.options,
        start=1,
    ):
        print(
            f"  {index}. {option}"
        )

    print()
    print(
        f"GENERATOR PROPOSED ANSWER: "
        f"{candidate.proposed_answer}"
    )

    print()
    print("CLASSIFICATION:")
    print(
        f"  Domain: "
        f"{classification.domain.value}"
    )
    print(
        f"  Subdomain: "
        f"{classification.subdomain}"
    )
    print(
        f"  Problem type: "
        f"{classification.problem_type}"
    )
    print(
        f"  Confidence: "
        f"{classification.confidence:.2f}"
    )

    # ---------------------------------------------------------
    # STEP 2 — INDEPENDENT VERIFICATION
    # ---------------------------------------------------------

    print()
    print("[2/3] INDEPENDENT VERIFICATION")

    print(
        "Running Solver A and Solver B independently..."
    )

    result_a = None
    result_b = None
    verifier_errors = {}

    verification_started = time.perf_counter()
    solver_a = SolverAgent()
    solver_b = SolverBAgent()

    with ThreadPoolExecutor(
        max_workers=2
    ) as executor:

        future_a = executor.submit(
            run_solver_a,
            candidate,
            classification,
            syllabus_context,
            solver_a,
        )

        future_b = executor.submit(
            run_solver_b,
            candidate,
            classification,
            syllabus_context,
            solver_b,
        )

        try:
            result_a = future_a.result()

        except Exception as exc:
            verifier_errors["solver_a"] = (
                f"{type(exc).__name__}: {exc}"
            )
            print()
            print(
                f"SOLVER A FAILED: "
                f"{type(exc).__name__}: {exc}"
            )

        try:
            result_b = future_b.result()

        except Exception as exc:
            verifier_errors["solver_b"] = (
                f"{type(exc).__name__}: {exc}"
            )
            print()
            print(
                f"SOLVER B FAILED: "
                f"{type(exc).__name__}: {exc}"
            )

    verification_elapsed = (
        time.perf_counter()
        - verification_started
    )

    print()
    print(
        f"Verification time: "
        f"{verification_elapsed:.1f}s"
    )

    if result_a is not None:
        print()
        print("--- SOLVER A ---")
        print(
            f"Answer: "
            f"{result_a.solver.selected_answer}"
        )
        print(
            f"Confidence: "
            f"{result_a.solver.confidence:.2f}"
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
            f"Unique: "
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
        print()
        print("--- SOLVER A ---")
        print("No verification evidence.")

    if result_b is not None:
        print()
        print("--- SOLVER B ---")
        print(
            f"Answer: "
            f"{result_b.solver.selected_answer}"
        )
        print(
            f"Confidence: "
            f"{result_b.solver.confidence:.2f}"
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
            f"Unique: "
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
        print()
        print("--- SOLVER B ---")
        print("No verification evidence.")

    # ---------------------------------------------------------
    # STEP 3 — VERIFICATION FIREWALL
    # ---------------------------------------------------------

    print()
    print("[3/3] VERIFICATION FIREWALL")

    firewall = VerificationFirewall()

    decision_result = firewall.decide(
        result_a=result_a,
        result_b=result_b,
    )

    print()
    print(
        f"Firewall: "
        f"{firewall.name}"
    )

    print(
        f"Version: "
        f"{firewall.version}"
    )

    print()
    print(
        f">>> FINAL DECISION: "
        f"{decision_result.decision.value.upper()} <<<"
    )

    if decision_result.reasons:
        print()
        print("PASSING EVIDENCE:")

        for reason in decision_result.reasons:
            print(
                f"  + {reason}"
            )

    if decision_result.critical_failures:
        print()
        print("CRITICAL FAILURES:")

        for failure in decision_result.critical_failures:
            print(
                f"  - {failure}"
            )

    elapsed = time.perf_counter() - started
    audit_record = AuditRecord(
        candidate=candidate,
        classification=classification,
        syllabus_context=syllabus_context,
        verifier_a=result_a,
        verifier_b=result_b,
        agent_models={
            "generator": generator.model,
            "solver_a": solver_a.model,
            "solver_b": solver_b.model,
        },
        verifier_errors=verifier_errors,
        firewall_name=firewall.name,
        firewall_version=firewall.version,
        decision=decision_result.decision,
        reasons=decision_result.reasons,
        critical_failures=decision_result.critical_failures,
        runtime_seconds=elapsed,
    )
    audit_path = audit_store.write(audit_record)

    print()
    print(
        f"Total question runtime: "
        f"{elapsed:.1f}s"
    )
    print(f"Audit record: {audit_path}")

    return {
        "number": number,
        "domain": domain,
        "decision": decision_result.decision.value,
        "runtime": elapsed,
        "solver_a": (
            result_a.solver.selected_answer
            if result_a is not None
            else "NO EVIDENCE"
        ),
        "solver_b": (
            result_b.solver.selected_answer
            if result_b is not None
            else "NO EVIDENCE"
        ),
    }


def main():
    print()
    print("=" * 70)
    print(
        "MULTI-DOMAIN VERIFICATION-FIRST "
        "BATCH EXPERIMENT"
    )
    print("=" * 70)

    print()
    print("Questions: 6")
    print("Physics:   2")
    print("Chemistry: 2")
    print("Biology:   2")

    results = []
    audit_store = JsonAuditStore()

    for item in QUESTIONS:
        result = run_one_question(item, audit_store)
        results.append(result)

    # ---------------------------------------------------------
    # FINAL SUMMARY
    # ---------------------------------------------------------

    print()
    print()
    print("=" * 70)
    print("FINAL BATCH SUMMARY")
    print("=" * 70)

    counts = {
        "accept": 0,
        "reject": 0,
        "abstain": 0,
    }

    for result in results:

        decision = result["decision"]

        if decision in counts:
            counts[decision] += 1

        print()
        print(
            f"Q{result['number']} "
            f"| {result['domain'].upper():9} "
            f"| {decision.upper():7}"
        )

        print(
            f"   Solver A: "
            f"{result.get('solver_a', 'N/A')}"
        )

        print(
            f"   Solver B: "
            f"{result.get('solver_b', 'N/A')}"
        )

        print(
            f"   Runtime: "
            f"{result['runtime']:.1f}s"
        )

        if result.get("reason"):
            print(
                f"   Reason: "
                f"{result['reason']}"
            )

    print()
    print("-" * 70)
    print(
        f"ACCEPT:  {counts['accept']}"
    )
    print(
        f"REJECT:  {counts['reject']}"
    )
    print(
        f"ABSTAIN: {counts['abstain']}"
    )
    print("-" * 70)

    print()
    print(
        "All six questions were processed."
    )

    print(
        "Verification failures are treated as "
        "missing evidence rather than publication evidence."
    )


if __name__ == "__main__":
    main()
