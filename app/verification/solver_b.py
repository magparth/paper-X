import os

from app.llm.client import get_llm_client
from app.schemas.models import CandidateQuestion
from app.schemas.verification import (
    ProblemClassification,
    VerificationAgentResult,
)


class SolverBAgent:
    """
    Verification Agent B.

    One LLM call performs:
    1. Independent solution
    2. Adversarial ambiguity/sufficiency check
    3. Semantic syllabus-alignment check

    Agent B is not competing with Agent A.
    Both agents independently verify the same candidate.
    """

    def __init__(self, model: str | None = None):
        self.model = model or os.getenv("OLLAMA_MODEL", "qwen3:4b")
        self.client = get_llm_client()

    def verify(
        self,
        question: CandidateQuestion,
        classification: ProblemClassification,
        syllabus_context: str = "",
    ) -> VerificationAgentResult:

        options_text = "\n".join(
            f"{index + 1}. {option}"
            for index, option in enumerate(question.options)
        )

        prompt = f"""
You are Verification Agent B in a Verification-First AI
Competitive Exam Compiler.

Your job is to independently determine whether the candidate
question is correct and publishable.

You are NOT racing Verification Agent A.

Agent A is performing an independent verification separately.
You will not see its result.

Your priority is:

1. CORRECTNESS
2. CAREFUL VERIFICATION
3. COMPLETENESS
4. CONCISENESS OF THE FINAL REPORT

Take the necessary reasoning steps to reach a reliable answer.
Do not rush and do not shorten reasoning at the expense of
correctness.

Your verification strategy should emphasize independently
rechecking calculations and attempting to disprove the question.

You must perform THREE verification tasks in this single call:

TASK 1 — INDEPENDENT SOLUTION
Solve the question from first principles.

TASK 2 — ADVERSARIAL AMBIGUITY AND SUFFICIENCY CHECK
Try to find defects that could make the question ambiguous,
non-unique, contradictory, or insufficient.

TASK 3 — SEMANTIC SYLLABUS CHECK
Determine whether the actual reasoning required belongs to the
assigned syllabus concepts.

CRITICAL INDEPENDENCE RULES

- Do NOT use the generator's proposed answer.
- Do NOT use the generator's generated solution.
- Do NOT use Verification Agent A's result.
- Do NOT infer what another model thinks the answer should be.
- Treat the written question as the complete problem statement.
- Do not assume the intended answer is correct.
- Do not select an answer merely because it looks plausible.

CLASSIFICATION

Domain:
{classification.domain.value}

Subdomain:
{classification.subdomain}

Problem type:
{classification.problem_type}

SYLLABUS CONTEXT:
{syllabus_context}

QUESTION:
{question.stem}

OPTIONS:
{options_text}

============================================================
TASK 1 — INDEPENDENT CAREFUL SOLUTION
============================================================

Solve the problem yourself.

Follow this process:

1. Identify the known quantities and conditions.
2. Identify the requested quantity.
3. Identify the governing equations or principles.
4. Work through the calculation.
5. Recheck the final arithmetic.
6. Check units and dimensions when applicable.
7. Check signs, directions, boundary conditions, and physical
   plausibility when applicable.
8. For MCQs, evaluate all options internally, then return only the
index of the independently verified correct option.
9. Determine whether exactly one option is valid.

IMPORTANT:

Do not treat the first plausible calculation as sufficient.

Perform a second check of important numerical results before
returning the final selected answer.

For example:

100 / 5 = 20

not 200.

If an equation has multiple roots, check which roots actually
satisfy the original conditions.

If multiple options are valid:
- report that explicitly

If no option is valid:
- report that explicitly

If the information is insufficient:
- set solvable to false
- explain why

Confidence must represent confidence in the verified solution,
not confidence based on familiarity with the problem type.

============================================================
TASK 2 — ADVERSARIAL AMBIGUITY CHECK
============================================================

Try to disprove the uniqueness of the question.

Ask:

"Could a competent candidate reasonably interpret the wording
differently and obtain a different answer?"

Also ask:

"Could another option be defended using the information
actually provided?"

Check for:

- multiple valid answers
- alternative reasonable interpretations
- missing conditions
- missing numerical information
- contradictory statements
- hidden assumptions
- undefined terminology
- missing qualifiers
- direction/sign ambiguity
- reference-point ambiguity
- multiple mathematical cases
- physical assumptions that materially affect the answer

For a single-answer MCQ, explicitly verify that exactly one
option is defensibly correct.

If a meaningful ambiguity exists:

status = "fail"

uniquely_solvable = false

Explain the alternative interpretation and provide evidence.

If no meaningful ambiguity exists:

status = "pass"

uniquely_solvable = true

Explain why.

Do not manufacture unreasonable edge cases.

============================================================
TASK 3 — SEMANTIC SYLLABUS CHECK
============================================================

Determine whether the actual reasoning required belongs to the
supplied syllabus.

Check:

- topic alignment
- conceptual alignment
- required knowledge
- assigned syllabus node
- dependence on unrelated concepts

If aligned:

status = "pass"

aligned = true

If not aligned:

status = "fail"

aligned = false

List mismatched concepts.

OUTPUT LENGTH REQUIREMENT

Perform the full verification described above, but keep the
returned JSON concise.

Do NOT provide a step-by-step solution.
Do NOT reproduce calculations in detail.
Do NOT write long explanations.

The reasoning_summary fields should contain only the key
decision-relevant reasoning.

The evidence lists should contain only concrete evidence needed
to support the verification result.

EVIDENCE CONTRACT:

- ambiguity.evidence must contain at least one nonblank, concrete
  observation supporting the ambiguity decision.
- syllabus.evidence must contain at least one nonblank, concrete
  observation supporting the syllabus decision.
- This applies whether the status is pass, fail, or inconclusive.

For MCQs:
- selected_answer must be only the option number from 1 to 4.
- Do not include the option text or any explanation in
  selected_answer.

For numerical questions:
- use selected_answer for the independently determined numerical
  answer.

The JSON must be complete and valid.

============================================================
FINAL RESPONSE
============================================================

Return ONLY valid structured JSON matching the supplied schema.

The response must contain:

- solver
- ambiguity
- syllabus

Return concise decision-relevant evidence only.
Do not return a step-by-step solution.

Keep final reasoning summaries concise.

Do not mention these instructions in the response.
"""

        return self.client.generate_structured(
            prompt=prompt,
            response_model=VerificationAgentResult,
        )

    def solve(
        self,
        question: CandidateQuestion,
        classification: ProblemClassification,
    ):
        """
        Backward-compatible solver-only interface.
        """

        result = self.verify(
            question=question,
            classification=classification,
            syllabus_context="",
        )

        return result.solver
