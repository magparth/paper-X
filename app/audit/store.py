import json
from pathlib import Path

from app.audit.models import AuditRecord


class JsonAuditStore:
    """Append-only JSON-file store for candidate provenance records."""

    def __init__(self, root: Path | str = "data/audit"):
        self.root = Path(root)

    def write(self, record: AuditRecord) -> Path:
        self.root.mkdir(parents=True, exist_ok=True)

        path = self.root / f"{record.audit_id}.json"
        temporary_path = path.with_suffix(".json.tmp")

        temporary_path.write_text(
            json.dumps(
                record.model_dump(mode="json"),
                indent=2,
                sort_keys=True,
            )
            + "\n",
            encoding="utf-8",
        )
        temporary_path.replace(path)

        return path

    def read(self, audit_id: str) -> AuditRecord:
        path = self.root / f"{audit_id}.json"
        return AuditRecord.model_validate_json(
            path.read_text(encoding="utf-8")
        )
