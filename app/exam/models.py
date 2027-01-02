from enum import Enum
from typing import Literal

from pydantic import BaseModel, Field, model_validator

from app.exam.calc import Given, Step


class Subject(str, Enum):
    MATHEMATICS = "mathematics"
    PHYSICS = "physics"
    CHEMISTRY = "chemistry"


class QuestionType(str, Enum):
    SINGLE_MCQ = "single_mcq"
    NUMERICAL = "numerical"


class DifficultyLevel(str, Enum):
    EASY = "easy"
    MEDIUM = "medium"
    HARD = "hard"


class Decision(str, Enum):
    ACCEPT = "accept"
    REJECT = "reject"
    ABSTAIN = "abstain"


# ---- exam configuration ----------------------------------------------------

class Topic(BaseModel):
    name: str
    scope: str


class Constant(BaseModel):
    """A standard value the exam allows; code adds it to any question that uses it."""

    name: str
    value: float
    unit: str = ""


class Section(BaseModel):
    name: str
    subject: Subject
    question_type: QuestionType
    level: str = Field(default="", max_length=60)
    count: int = Field(default=0, ge=0)
    marks: float = Field(gt=0)
    negative_marks: float = Field(default=0, ge=0)
    difficulty: DifficultyLevel = DifficultyLevel.MEDIUM
    # Questions per difficulty. When given, it replaces "count" and "difficulty".
    difficulty_mix: dict[DifficultyLevel, int] | None = None
    topics: list[Topic] = Field(min_length=1)
    constants: list[Constant] = Field(default_factory=list)

    @model_validator(mode="after")
    def needs_questions(self):
        if self.difficulty_mix is not None:
            self.count = sum(self.difficulty_mix.values())
        if self.count < 1 or min((self.difficulty_mix or {"": 0}).values()) < 0:
            raise ValueError("a section needs at least one question")
        return self

    def difficulties(self) -> list[DifficultyLevel]:
        """The difficulty of each question, easiest first."""
        if self.difficulty_mix is None:
            return [self.difficulty] * self.count
        return [d for d in DifficultyLevel for _ in range(self.difficulty_mix.get(d, 0))]


class AgentModels(BaseModel):
    author: str = "qwen3:4b"
    solver_a: str = "qwen3:8b"
    solver_b: str = "qwen3:4b"
    critic: str = "qwen3:8b"
    planner: str = "qwen3:8b"

    @model_validator(mode="after")
    def solvers_must_differ(self):
        if self.solver_a == self.solver_b:
            raise ValueError("solver_a and solver_b must be different models")
        return self


class ExamConfig(BaseModel):
    exam_id: str = Field(pattern=r"^[A-Za-z0-9_-]{1,64}$")
    title: str
    duration_minutes: int = Field(gt=0)
    instructions: list[str] = Field(default_factory=list)
    models: AgentModels = Field(default_factory=AgentModels)
    max_attempts_per_question: int = Field(default=8, gt=0)
    # Slots still empty after the first pass get this many more attempt budgets each.
    refill_rounds: int = Field(default=2, ge=0)
    # A slot still empty after that may be written on another topic of its section.
    topic_fallback: bool = True
    # Chosen when the exam is created and stored with it, so a run can be repeated exactly.
    seed: int | None = Field(default=None, ge=0)
    sections: list[Section] = Field(min_length=1)


class Slot(BaseModel):
    """One question the paper needs. Filling every slot satisfies the blueprint."""

    slot_id: str
    section: str
    subject: Subject
    level: str = ""
    topic: Topic
    question_type: QuestionType
    difficulty: DifficultyLevel
    marks: float
    negative_marks: float
    constants: list[Constant] = Field(default_factory=list)


# ---- structured agent outputs ----------------------------------------------

class WrongApproach(BaseModel):
    mistake: str = Field(max_length=200)
    expression: str = Field(max_length=300)


class AuthorDraft(BaseModel):
    idea: str = Field(max_length=300)
    stem: str = Field(min_length=20, max_length=900)
    givens: list[Given] = Field(min_length=1, max_length=8)
    steps: list[Step] = Field(min_length=1, max_length=8)
    answer_unit: str = Field(max_length=40)
    wrong_approaches: list[WrongApproach] = Field(default_factory=list, max_length=4)


class SolverDraft(BaseModel):
    reasoning: str = Field(max_length=900)
    solvable: bool
    issue: str = Field(max_length=300)
    givens: list[Given] = Field(max_length=10)
    steps: list[Step] = Field(max_length=10)


class TopicReport(BaseModel):
    reasoning: str = Field(max_length=400)
    choice: int = Field(ge=0)


class CriticReport(BaseModel):
    analysis: str = Field(max_length=900)
    enough_information: bool
    one_interpretation: bool
    consistent_and_realistic: bool
    within_topic: bool
    issue: str = Field(max_length=300)


# ---- evidence and results --------------------------------------------------

class Item(BaseModel):
    """A question whose key, options and solution were computed by code."""

    stem: str
    answer: str
    answer_value: float
    answer_unit: str
    options: list[str] = Field(default_factory=list)
    correct_option: int | None = None
    solution: list[str]
    draft: AuthorDraft


class SolverEvidence(BaseModel):
    solver: str
    model: str
    status: Literal["agrees", "disagrees", "unsolvable", "unusable"]
    detail: str
    draft: SolverDraft | None = None


class Verdict(BaseModel):
    decision: Decision
    failures: list[str] = Field(default_factory=list)
    missing: list[str] = Field(default_factory=list)


class Idea(BaseModel):
    """One question idea from the planner: what happens, what is asked, how it is solved."""

    skill: str = ""  # the part of the scope it tests; every idea a different one
    situation: str = Field(min_length=1)
    find: str = Field(min_length=1)
    method: str = Field(min_length=1)


class TopicPlan(BaseModel):
    ideas: list[Idea] = Field(min_length=1)


class Brief(BaseModel):
    """What one author attempt is asked to be about (see variety.py)."""

    idea: Idea | None = None
    shape: str


class Attempt(BaseModel):
    """Audit record of one candidate, accepted or not."""

    slot_id: str
    number: int
    recorded_at: str
    policy_version: str
    models: AgentModels
    seed: int
    topic: str | None = None  # the topic it was written for; older records leave it out
    brief: Brief | None = None
    copied: str | None = None  # the earlier question a rejected duplicate repeats
    draft: AuthorDraft | None = None
    item: Item | None = None
    solvers: list[SolverEvidence] = Field(default_factory=list)
    topic_found: str | None = None
    critic: CriticReport | None = None
    verdict: Verdict
    seconds: float
