import os

from app.llm.client import get_llm_client
from app.schemas.models import CandidateQuestion
from app.schemas.verification import (
    ProblemClassification,
    VerificationAgentType,
    VerificationPlan,
)


class DomainClassificationAgent:
    """
    Classifies a candidate question and proposes a
    verification plan.

    This agent does NOT decide whether the question is correct.
    """

    def __init__(self, model: str | None = None):
        self.model = model or os.getenv(
            "OLLAMA_MODEL",
            "qwen3:4b",
        )

        self.client = get_llm_client()

    def classify(
        self,
        question: CandidateQuestion,
    ) -> VerificationPlan:

        prompt = f"""
You are a domain-classification agent in a
Verification-First AI Competitive Exam Compiler.

Your job is ONLY to classify the candidate question
and determine which verification agents should inspect it.

Do NOT decide whether the answer is correct.

Do NOT verify the proposed answer.

Do NOT judge whether the generated solution is correct.

QUESTION:

{question.stem}

OPTIONS:

{question.options}

SYLLABUS NODE IDS:

{question.syllabus_node_ids}

ALLOWED DOMAINS:

- mathematics
- physics

CLASSIFICATION RULES:

1. Select exactly one domain.

2. Identify the most appropriate subdomain.

3. Identify a concise problem type.

4. Select verification agents that are actually relevant.

5. ALWAYS include:
   - solver
   - ambiguity_checker

6. Include numerical_checker when numerical calculation
   is relevant.

7. Include unit_checker when physical quantities,
   dimensions, or units are relevant.

8. Include domain_verifier when subject-specific reasoning
   is required.

9. Include duplicate_checker only when appropriate.

10. Do not invent unsupported domains.

11. If classification is uncertain, use a lower confidence.

12. Confidence represents confidence in classification,
    NOT confidence that the question is correct.

13. Keep reasoning_summary concise.

Return only the structured classification.
"""

        classification = self.client.generate_structured(
            prompt=prompt,
            response_model=ProblemClassification,
        )

        sequence = list(
            dict.fromkeys(
                classification.required_verification_agents
            )
        )

        return VerificationPlan(
            classification=classification,
            agent_sequence=sequence,
            requires_deterministic_check=(
                VerificationAgentType.NUMERICAL_CHECKER in sequence
                or VerificationAgentType.UNIT_CHECKER in sequence
            ),
            can_abstain=True,
        )