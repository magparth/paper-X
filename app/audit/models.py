from datetime import datetime, timezone
from typing import Literal
from uuid import uuid4

from pydantic import BaseModel, Field

from app.schemas.models import CandidateQuestion, Decision
from app.schemas.verification import (
    ProblemClassification,
    VerificationAgentResult,
)


class AuditRecord(BaseModel):
    """Immutable provenance record for one candidate-question run."""

    audit_id: str = Field(
        default_factory=lambda: uuid4().hex,
        min_length=1,
    )
    recorded_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc)
    )
    schema_version: Literal["v1"] = "v1"

    candidate: CandidateQuestion | None = None
    classification: ProblemClassification | None = None
    syllabus_context: str

    verifier_a: VerificationAgentResult | None = None
    verifier_b: VerificationAgentResult | None = None
    agent_models: dict[str, str] = Field(default_factory=dict)
    verifier_errors: dict[str, str] = Field(default_factory=dict)

    firewall_name: str
    firewall_version: str
    decision: Decision
    reasons: list[str] = Field(default_factory=list)
    critical_failures: list[str] = Field(default_factory=list)

    generation_error: str | None = None
    runtime_seconds: float = Field(ge=0.0)
