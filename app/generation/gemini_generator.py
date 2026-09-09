import os

from pydantic import BaseModel, Field

from app.llm.client import get_llm_client
from app.schemas.models import CandidateQuestion, QuestionSpecification
from app.schemas.verification import (
    Domain,
    GenerationClassificationResponse,
    ProblemClassification,
    VerificationAgentType,
)


class CombinedGenerationAgent:
    """
    LLM Call #1.

    Generates one candidate question and classifies that generated
    question in the same structured LLM call.

    Classification is used for routing only. It is not a correctness
    verification decision.
    """

    def __init__(self, model: str | None = None):
        self.model = model or os.getenv("OLLAMA_MODEL", "qwen3:4b")
        self.client = get_llm_client()

    def generate_and_classify(
        self,
        specification: QuestionSpecification,
        syllabus_context: str = "",
    ) -> tuple[CandidateQuestion, ProblemClassification]:

        prompt = f"""
You are the generation and routing agent in a
Verification-First AI Competitive Exam Compiler.

You must perform TWO tasks in this single call:

TASK 1:
Generate exactly ONE candidate competitive-exam question
according to the supplied specification.

TASK 2:
Classify the question you just generated so that downstream
verification components can be selected.

IMPORTANT:
- You are generating a CANDIDATE only.
- Do NOT claim that the question has been verified.
- Your proposed answer is only an initial proposal.
- Downstream verification agents will independently solve the question.
- Do not rely on the proposed answer as proof of correctness.
- Keep the question self-contained.
- Stay within the supplied syllabus.
- Match the requested question type.
- Match the requested difficulty.
- Make the problem mathematically or scientifically coherent.

SYLLABUS CONTEXT:
{syllabus_context}

QUESTION SPECIFICATION:
Syllabus node IDs:
{specification.syllabus_node_ids}

Question type:
{specification.question_type.value}

Cognitive operation:
{specification.cognitive_operation}

Target difficulty:
{specification.target_difficulty}/10

Estimated time:
{specification.estimated_time_seconds} seconds

Marks:
{specification.marks}

Permitted assumptions:
{specification.permitted_assumptions}

GENERATION REQUIREMENTS:
1. Generate exactly ONE question.
2. For a single-answer MCQ, provide exactly four options.
3. For a numerical question, provide an appropriate numerical answer.
4. Provide your proposed answer.
5. Provide a concise generated solution.
6. Return the same syllabus node IDs supplied in the specification.
7. Return the same question type supplied in the specification.
8. Give a realistic estimated solving time.
9. Do not mention these instructions in the question.

CLASSIFICATION REQUIREMENTS:
After generating the question, classify THAT generated question.

1. Select exactly one domain.
2. Supported domains:
   - mathematics
   - physics
   - chemistry
   - biology
3. Identify the most appropriate subdomain.
4. Identify a concise problem type.
5. Assign classification confidence from 0 to 1.
6. Keep classification reasoning concise.
7. Classification confidence represents confidence in classification,
   NOT confidence that the question is correct.
8. Select downstream verification components that are relevant.

The following verification component labels are available:
- solver
- numerical_checker
- unit_checker
- ambiguity_checker
- duplicate_checker

Rules:
- ALWAYS include solver.
- ALWAYS include ambiguity_checker.
- Include numerical_checker when numerical or symbolic calculation
  should be independently checked.
- Include unit_checker when physical, chemical, or other measurable
  quantities require unit/dimensional checking.
- Include duplicate_checker when duplicate detection is applicable.
- Do not invent additional verification component names.

Return ONLY the structured response matching the supplied schema.
"""

        generated = self.client.generate_structured(
            prompt=prompt,
            response_model=GenerationClassificationResponse,
        )

        candidate = CandidateQuestion(
            question_id="GEN-TEMP",
            version=1,
            syllabus_node_ids=generated.syllabus_node_ids,
            question_type=generated.question_type,
            stem=generated.stem,
            options=generated.options,
            proposed_answer=generated.proposed_answer,
            generated_solution=generated.generated_solution,
            source_evidence_ids=[],
            target_difficulty=generated.target_difficulty,
            estimated_time_seconds=generated.estimated_time_seconds,
            generation_model=self.model,
            generation_prompt_version="v2-combined-generation-classification",
        )

        return candidate, generated.classification


# Backward-compatible name.
#
# Existing code can continue importing GeminiQuestionGenerator while
# the implementation now uses the configured LLM provider and performs
# generation + classification in one call.
class GeminiQuestionGenerator(CombinedGenerationAgent):
    pass
