from dataclasses import dataclass

from app.schemas.models import Decision
from app.schemas.verification import VerificationAgentResult


@dataclass
class DecisionResult:
    """
    Final decision produced by the Verification Firewall.

    The firewall does not solve the question itself.
    It evaluates independent verification evidence.

    Missing or inconclusive evidence leads to ABSTAIN.
    Definite verification failures lead to REJECT.
    Only complete, mutually consistent evidence can ACCEPT.
    """

    decision: Decision
    reasons: list[str]
    critical_failures: list[str]


class VerificationFirewall:
    """
    Conservative publication gate for candidate questions.

    The firewall requires evidence from both independent
    verification agents.

    REJECT:
    - Solver A says the question is unsolvable
    - Solver B says the question is unsolvable
    - Solver A detects meaningful ambiguity
    - Solver B detects meaningful ambiguity
    - Solver A finds syllabus misalignment
    - Solver B finds syllabus misalignment
    - independent solvers disagree

    ABSTAIN:
    - Agent A evidence is missing
    - Agent B evidence is missing
    - required evidence is unknown/inconclusive
    - an answer is missing

    ACCEPT:
    - both verification agents are present
    - both consider the question solvable
    - both select the same answer
    - both find the question uniquely solvable
    - both find the question syllabus-aligned
    """

    name = "verification_firewall"
    version = "v2-no-mechanical-mcq-validator"

    def decide(
        self,
        result_a: VerificationAgentResult | None,
        result_b: VerificationAgentResult | None,
    ) -> DecisionResult:

        reasons: list[str] = []
        critical_failures: list[str] = []

        # ---------------------------------------------------------
        # REQUIRED EVIDENCE
        # ---------------------------------------------------------

        if result_a is None:
            return DecisionResult(
                decision=Decision.ABSTAIN,
                reasons=[
                    "Verification Agent A evidence is missing."
                ],
                critical_failures=[],
            )

        if result_b is None:
            return DecisionResult(
                decision=Decision.ABSTAIN,
                reasons=[
                    "Verification Agent B evidence is missing."
                ],
                critical_failures=[],
            )

        # ---------------------------------------------------------
        # SOLVABILITY
        # ---------------------------------------------------------

        if result_a.solver.solvable is False:
            critical_failures.append(
                "Verification Agent A determined that "
                "the question is not solvable."
            )
        else:
            reasons.append(
                "Verification Agent A considers the "
                "question solvable."
            )

        if result_b.solver.solvable is False:
            critical_failures.append(
                "Verification Agent B determined that "
                "the question is not solvable."
            )
        else:
            reasons.append(
                "Verification Agent B considers the "
                "question solvable."
            )

        # ---------------------------------------------------------
        # INDEPENDENT ANSWER AGREEMENT
        # ---------------------------------------------------------

        answer_a = result_a.solver.selected_answer.strip()
        answer_b = result_b.solver.selected_answer.strip()

        if not answer_a or not answer_b:
            return DecisionResult(
                decision=Decision.ABSTAIN,
                reasons=[
                    "One or more independent solvers "
                    "returned an empty answer."
                ],
                critical_failures=[],
            )

        if answer_a != answer_b:
            critical_failures.append(
                "Independent verification agents "
                "disagree on the selected answer."
            )
        else:
            reasons.append(
                "Independent verification agents "
                "agree on the selected answer."
            )

        # ---------------------------------------------------------
        # AMBIGUITY
        # ---------------------------------------------------------

        ambiguity_a = result_a.ambiguity

        if ambiguity_a.status == "fail":
            critical_failures.append(
                "Verification Agent A detected "
                "meaningful ambiguity or insufficiency."
            )

        elif ambiguity_a.status == "pass":
            if ambiguity_a.uniquely_solvable:
                reasons.append(
                    "Verification Agent A found the "
                    "question uniquely solvable."
                )
            else:
                critical_failures.append(
                    "Verification Agent A reported that "
                    "the question is not uniquely solvable."
                )

        else:
            return DecisionResult(
                decision=Decision.ABSTAIN,
                reasons=[
                    "Verification Agent A ambiguity "
                    "evidence is inconclusive."
                ],
                critical_failures=[],
            )

        ambiguity_b = result_b.ambiguity

        if ambiguity_b.status == "fail":
            critical_failures.append(
                "Verification Agent B detected "
                "meaningful ambiguity or insufficiency."
            )

        elif ambiguity_b.status == "pass":
            if ambiguity_b.uniquely_solvable:
                reasons.append(
                    "Verification Agent B found the "
                    "question uniquely solvable."
                )
            else:
                critical_failures.append(
                    "Verification Agent B reported that "
                    "the question is not uniquely solvable."
                )

        else:
            return DecisionResult(
                decision=Decision.ABSTAIN,
                reasons=[
                    "Verification Agent B ambiguity "
                    "evidence is inconclusive."
                ],
                critical_failures=[],
            )

        # ---------------------------------------------------------
        # SYLLABUS ALIGNMENT
        # ---------------------------------------------------------

        syllabus_a = result_a.syllabus

        if syllabus_a.status == "fail":
            critical_failures.append(
                "Verification Agent A found the question "
                "misaligned with the syllabus."
            )

        elif syllabus_a.status == "pass":
            if syllabus_a.aligned:
                reasons.append(
                    "Verification Agent A found the "
                    "question syllabus-aligned."
                )
            else:
                critical_failures.append(
                    "Verification Agent A found the "
                    "question syllabus-misaligned."
                )

        else:
            return DecisionResult(
                decision=Decision.ABSTAIN,
                reasons=[
                    "Verification Agent A syllabus "
                    "evidence is inconclusive."
                ],
                critical_failures=[],
            )

        syllabus_b = result_b.syllabus

        if syllabus_b.status == "fail":
            critical_failures.append(
                "Verification Agent B found the question "
                "misaligned with the syllabus."
            )

        elif syllabus_b.status == "pass":
            if syllabus_b.aligned:
                reasons.append(
                    "Verification Agent B found the "
                    "question syllabus-aligned."
                )
            else:
                critical_failures.append(
                    "Verification Agent B found the "
                    "question syllabus-misaligned."
                )

        else:
            return DecisionResult(
                decision=Decision.ABSTAIN,
                reasons=[
                    "Verification Agent B syllabus "
                    "evidence is inconclusive."
                ],
                critical_failures=[],
            )

        # ---------------------------------------------------------
        # FINAL DECISION
        # ---------------------------------------------------------

        if critical_failures:
            return DecisionResult(
                decision=Decision.REJECT,
                reasons=reasons,
                critical_failures=critical_failures,
            )

        reasons.append(
            "All required independent verification gates passed."
        )

        return DecisionResult(
            decision=Decision.ACCEPT,
            reasons=reasons,
            critical_failures=[],
        )
