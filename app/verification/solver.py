import os

from app.llm.client import get_llm_client
from app.schemas.models import CandidateQuestion
from app.schemas.verification import (
    ProblemClassification,
    SolverResult,
    VerificationAgentResult,
)


class SolverAgent:
    """
    Verification Agent A.

    One LLM call performs:
    1. Independent solution
    2. Adversarial ambiguity/sufficiency check
    3. Semantic syllabus-alignment check

    Agent A is not competing with Agent B.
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
You are Verification Agent A in a Verification-First AI
Competitive Exam Compiler.

Your job is to determine whether the candidate question is
actually correct and publishable.

You are NOT racing another agent.

A second verification agent will independently perform the
same task. The two results will later be compared.

Your priority is:
1. CORRECTNESS
2. CAREFUL VERIFICATION
3. COMPLETENESS
4. CONCISENESS OF THE FINAL REPORT

Do not sacrifice correctness for speed.

You must perform THREE verification tasks in this single call:

TASK 1 — INDEPENDENT SOLUTION
Solve the question carefully from first principles.

TASK 2 — ADVERSARIAL AMBIGUITY AND SUFFICIENCY CHECK
Try to find defects that could make the question non-unique,
ambiguous, contradictory, or insufficiently specified.

TASK 3 — SEMANTIC SYLLABUS CHECK
Determine whether the actual reasoning required belongs to the
assigned syllabus concepts.

CRITICAL INDEPENDENCE RULES

- Do NOT use the generator's proposed answer.
- Do NOT use the generator's generated solution.
- Do NOT use another verification agent's result.
- Do NOT assume the generator is correct.
- Treat the question itself as the only source of truth.
- Do not infer the intended answer when the written question
  gives a different result.
- Do not agree with a likely answer merely because it appears
  plausible.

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
TASK 1 — CAREFUL INDEPENDENT SOLUTION
============================================================

Solve the problem yourself.

Use the following process:

1. Identify all given quantities and conditions.
2. Identify exactly what the question asks.
3. Identify the governing equation, principle, or concept.
4. Substitute the values carefully.
5. Perform the calculation carefully.
6. Recalculate important numerical results before deciding.
7. Check units and dimensions when applicable.
8. Check signs, directions, limiting cases, and physical
   plausibility when applicable.
9. For MCQs, evaluate all options internally, then return only the
index of the independently verified correct option.
10. Determine whether exactly one option is correct.

IMPORTANT NUMERICAL RULE:

Do not rely on a quick mental calculation for the final answer.

After obtaining the result, independently check the arithmetic
before returning your selected answer.

For example, if calculating:

100 / 5

explicitly verify that the result is 20 before reporting it.

If an algebraic equation produces multiple mathematical roots,
determine whether all roots satisfy the original problem conditions.

If multiple options are correct:
- report that clearly
- do not arbitrarily select one

If no option is correct:
- report that clearly

If the question lacks sufficient information:
- set solvable to false
- explain what information is missing

The solver confidence must represent confidence in the
CORRECTNESS OF YOUR OWN VERIFIED SOLUTION.

Do not assign high confidence merely because the problem looks
familiar.

============================================================
TASK 2 — ADVERSARIAL AMBIGUITY / SUFFICIENCY CHECK
============================================================

Now try to BREAK the question.

Do not merely confirm that it looks clear.

Ask:

"Can a competent candidate reasonably interpret this question
in another way that changes the answer?"

Also ask:

"Can another valid answer be defended using the wording
exactly as written?"

Check for:

- multiple valid answers
- multiple reasonable interpretations
- missing information
- hidden assumptions
- contradictory conditions
- undefined terminology
- missing qualifiers
- incorrect reference points
- sign/direction ambiguity
- time-interval ambiguity
- mathematical cases that were not specified
- physical conditions that were not specified

For a single-answer MCQ, explicitly determine:

- Is exactly one option defensibly correct?
- Is another option also defensibly correct?
- Is the question relying on an unstated qualifier?
- Does the wording permit a competent candidate to choose
  another answer?

If a meaningful ambiguity exists:

status = "fail"

uniquely_solvable = false

Describe the alternative interpretation and provide evidence.

If no meaningful ambiguity exists:

status = "pass"

uniquely_solvable = true

Explain why the wording determines a unique answer.

Do NOT manufacture absurd or technically irrelevant
interpretations.

============================================================
TASK 3 — SEMANTIC SYLLABUS CHECK
============================================================

Determine whether the actual reasoning required by the question
belongs to the supplied syllabus.

Check:

- topic alignment
- conceptual alignment
- required mathematical/scientific knowledge
- whether the assigned syllabus concept is genuinely tested
- whether an unrelated concept is doing most of the work

If aligned:

status = "pass"

aligned = true

If not aligned:

status = "fail"

aligned = false

List the mismatched concepts.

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

Keep the reasoning summaries concise AFTER completing the full
verification.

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
    ) -> SolverResult:
        """
        Backward-compatible solver-only interface.
        """

        result = self.verify(
            question=question,
            classification=classification,
            syllabus_context="",
        )

        return result.solver
