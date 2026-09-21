from enum import Enum
from typing import Annotated, Literal

from pydantic import BaseModel, Field, model_validator


ShortText = Annotated[str, Field(max_length=500)]
EvidenceText = Annotated[str, Field(max_length=300)]


class Domain(str, Enum):
    MATHEMATICS = "mathematics"
    PHYSICS = "physics"
    CHEMISTRY = "chemistry"
    BIOLOGY = "biology"


class VerificationAgentType(str, Enum):
    SOLVER = "solver"
    NUMERICAL_CHECKER = "numerical_checker"
    UNIT_CHECKER = "unit_checker"
    AMBIGUITY_CHECKER = "ambiguity_checker"
    DUPLICATE_CHECKER = "duplicate_checker"


class ProblemClassification(BaseModel):
    domain: Domain
    subdomain: str = Field(max_length=120)
    problem_type: str = Field(max_length=120)
    confidence: float = Field(ge=0.0, le=1.0)
    reasoning_summary: ShortText
    required_verification_agents: list[VerificationAgentType] = Field(
        default_factory=list,
        max_length=5,
    )


class VerificationPlan(BaseModel):
    classification: ProblemClassification
    agent_sequence: list[VerificationAgentType]
    requires_deterministic_check: bool = False
    can_abstain: bool = True


class GenerationClassificationResponse(BaseModel):
    """
    Output of LLM Call #1.

    The current prototype generates single-answer MCQs.
    Therefore exactly four options are required.
    """

    stem: str = Field(max_length=1_200)

    options: list[Annotated[str, Field(max_length=300)]] = Field(
        min_length=4,
        max_length=4,
    )

    proposed_answer: str = Field(max_length=300)
    generated_solution: str = Field(max_length=1_000)
    syllabus_node_ids: list[Annotated[str, Field(max_length=100)]] = Field(
        max_length=20
    )

    question_type: str = Field(max_length=50)

    target_difficulty: float = Field(
        ge=1.0,
        le=10.0,
    )

    estimated_time_seconds: int = Field(
        gt=0,
    )

    classification: ProblemClassification

    @model_validator(mode="after")
    def validate_mcq_contract(self):
        if self.question_type != "single_mcq":
            raise ValueError(
                "Current generation prototype requires "
                "question_type='single_mcq'."
            )

        if len(self.options) != 4:
            raise ValueError(
                "Single-answer MCQ must contain exactly "
                "four options."
            )

        if len({
            option.strip().lower()
            for option in self.options
        }) != 4:
            raise ValueError(
                "Single-answer MCQ options must be distinct."
            )

        return self


class SemanticCheckResult(BaseModel):
    """
    Structured semantic evidence produced by a verification agent.
    """

    status: Literal["pass", "fail", "inconclusive"]
    confidence: float = Field(ge=0.0, le=1.0)
    reasoning_summary: ShortText
    evidence: list[EvidenceText] = Field(
        default_factory=list,
        min_length=1,
        max_length=3,
        validate_default=True,
    )

    @model_validator(mode="after")
    def validate_evidence(self):
        if not self.reasoning_summary.strip():
            raise ValueError(
                "Verification reasoning_summary must not be blank."
            )

        if any(not item.strip() for item in self.evidence):
            raise ValueError(
                "Verification evidence entries must not be blank."
            )

        return self


class AmbiguityCheckResult(SemanticCheckResult):
    """
    Result of an adversarial ambiguity/sufficiency check.
    """

    alternative_interpretations: list[EvidenceText] = Field(
        default_factory=list,
        max_length=2,
    )

    uniquely_solvable: bool


class SyllabusCheckResult(SemanticCheckResult):
    """
    Result of semantic syllabus-alignment checking.
    """

    aligned: bool
    mismatched_concepts: list[EvidenceText] = Field(
        default_factory=list,
        max_length=4,
    )


class SolverResult(BaseModel):
    """
    Independent solution produced by a solver agent.

    The solver must not receive the generator's proposed answer
    or generated solution.
    """

    selected_answer: str = Field(max_length=300)
    reasoning_summary: ShortText
    confidence: float = Field(ge=0.0, le=1.0)
    assumptions: list[EvidenceText] = Field(
        default_factory=list,
        max_length=3,
    )
    solvable: bool = True

    @model_validator(mode="after")
    def validate_solver_evidence(self):
        if not self.selected_answer.strip():
            raise ValueError(
                "Solver selected_answer must not be blank."
            )

        if not self.reasoning_summary.strip():
            raise ValueError(
                "Solver reasoning_summary must not be blank."
            )

        if any(not item.strip() for item in self.assumptions):
            raise ValueError(
                "Solver assumptions must not contain blank entries."
            )

        return self


class VerificationAgentResult(BaseModel):
    """
    Complete output of one independent verification agent.

    Each verification agent independently:
    - solves the question
    - attacks ambiguity
    - checks semantic syllabus alignment

    The two verification agents must not see each other's results.
    """

    solver: SolverResult
    ambiguity: AmbiguityCheckResult
    syllabus: SyllabusCheckResult
