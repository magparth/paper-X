from enum import Enum

from pydantic import BaseModel, Field, model_validator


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
    subdomain: str
    problem_type: str
    confidence: float = Field(ge=0.0, le=1.0)
    reasoning_summary: str
    required_verification_agents: list[VerificationAgentType] = Field(
        default_factory=list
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

    stem: str

    options: list[str] = Field(
        min_length=4,
        max_length=4,
    )

    proposed_answer: str
    generated_solution: str
    syllabus_node_ids: list[str]

    question_type: str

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

    status: str
    confidence: float = Field(ge=0.0, le=1.0)
    reasoning_summary: str
    evidence: list[str] = Field(default_factory=list)


class AmbiguityCheckResult(SemanticCheckResult):
    """
    Result of an adversarial ambiguity/sufficiency check.
    """

    alternative_interpretations: list[str] = Field(
        default_factory=list
    )

    uniquely_solvable: bool


class SyllabusCheckResult(SemanticCheckResult):
    """
    Result of semantic syllabus-alignment checking.
    """

    aligned: bool
    mismatched_concepts: list[str] = Field(
        default_factory=list
    )


class SolverResult(BaseModel):
    """
    Independent solution produced by a solver agent.

    The solver must not receive the generator's proposed answer
    or generated solution.
    """

    selected_answer: str
    reasoning_summary: str
    confidence: float = Field(ge=0.0, le=1.0)
    assumptions: list[str] = Field(default_factory=list)
    solvable: bool = True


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
