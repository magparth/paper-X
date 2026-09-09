from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field


class Subject(str, Enum):
    MATHEMATICS = "mathematics"
    PHYSICS = "physics"


class QuestionType(str, Enum):
    SINGLE_MCQ = "single_mcq"
    NUMERICAL = "numerical"


class DifficultyLevel(str, Enum):
    EASY = "easy"
    MEDIUM = "medium"
    HARD = "hard"


class ValidationStatus(str, Enum):
    PASS = "pass"
    FAIL = "fail"
    UNKNOWN = "unknown"


class Decision(str, Enum):
    ACCEPT = "accept"
    REJECT = "reject"
    ABSTAIN = "abstain"


class SyllabusNode(BaseModel):
    node_id: str
    parent_id: Optional[str] = None

    canonical_name: str
    aliases: list[str] = Field(default_factory=list)
    description: Optional[str] = None

    learning_objectives: list[str] = Field(default_factory=list)
    prerequisite_node_ids: list[str] = Field(default_factory=list)

    importance_weight: float = 1.0
    expected_depth: Optional[int] = None

    allowed_question_types: list[QuestionType] = Field(default_factory=list)
    allowed_cognitive_levels: list[str] = Field(default_factory=list)

    difficulty_min: float = 1.0
    difficulty_max: float = 10.0

    source_reference_ids: list[str] = Field(default_factory=list)

    inclusions: list[str] = Field(default_factory=list)
    exclusions: list[str] = Field(default_factory=list)


class Syllabus(BaseModel):
    syllabus_id: str
    version: str
    subject: Subject

    title: str
    nodes: list[SyllabusNode] = Field(default_factory=list)


class QuestionSpecification(BaseModel):
    spec_id: str

    syllabus_node_ids: list[str]

    question_type: QuestionType
    cognitive_operation: str

    target_difficulty: float = Field(ge=1.0, le=10.0)
    estimated_time_seconds: int = Field(gt=0)

    marks: float = Field(gt=0)

    permitted_assumptions: list[str] = Field(default_factory=list)
    required_evidence: bool = False


class CandidateQuestion(BaseModel):
    question_id: str
    version: int = 1

    syllabus_node_ids: list[str]

    question_type: QuestionType

    stem: str
    options: list[str] = Field(default_factory=list)

    proposed_answer: str
    generated_solution: Optional[str] = None

    source_evidence_ids: list[str] = Field(default_factory=list)

    target_difficulty: float = Field(ge=1.0, le=10.0)
    estimated_time_seconds: Optional[int] = None

    generation_model: str
    generation_prompt_version: str


class ValidatorResult(BaseModel):
    validator_name: str
    validator_version: str

    status: ValidationStatus

    confidence: Optional[float] = Field(
        default=None,
        ge=0.0,
        le=1.0,
    )

    message: Optional[str] = None
    evidence: list[str] = Field(default_factory=list)


class VerificationCertificate(BaseModel):
    question_id: str
    question_version: int

    results: list[ValidatorResult] = Field(default_factory=list)

    decision: Decision

    trust_tier: Optional[str] = None

    predicted_difficulty: Optional[float] = None
    estimated_time_seconds: Optional[int] = None

    timestamp: str