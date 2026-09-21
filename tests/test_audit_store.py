from app.audit import AuditRecord, JsonAuditStore
from app.schemas.models import Decision


def test_json_audit_store_persists_and_reads_a_record():
    store = JsonAuditStore("data/audit/test-audit-store")
    record = AuditRecord(
        syllabus_context="Mechanics: force and acceleration.",
        firewall_name="verification_firewall",
        firewall_version="v2",
        decision=Decision.ABSTAIN,
        reasons=["Verification Agent A evidence is missing."],
        runtime_seconds=1.25,
    )

    path = store.write(record)
    restored = store.read(record.audit_id)

    assert path.exists()
    assert restored == record
