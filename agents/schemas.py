from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional
from datetime import datetime, timezone
@dataclass
class EvidenceRecord:

    evidence_id: str

    source: str

    evidence_type: str

    description: str

    observed_at_node: Optional[int] = None

    supports: str = "undetermined"

    limitations: str = ""


@dataclass
class AgentFinding:

    agent_name: str

    finding: str

    evidence_ids: List[str] = field(
        default_factory=list
    )

    confidence_label: str = "not_assessed"

    uncertainty: str = ""


@dataclass
class RetrievedSource:

    document_id: str

    chunk_id: str

    title: str

    similarity_score: float

    source_type: str


@dataclass
class RiskGraphCase:

    case_id: str

    schema_version: str

    created_at_utc: str

    transaction: Dict[str, Any]

    model_scores: Dict[str, float]

    model_thresholds: Dict[str, float]

    alert_status: str

    investigation_status: str

    evidence: List[EvidenceRecord] = field(
        default_factory=list
    )

    retrieved_knowledge: List[RetrievedSource] = field(
        default_factory=list
    )

    findings: List[AgentFinding] = field(
        default_factory=list
    )

    recommended_action: str = "pending_investigation"

    limitations: List[str] = field(
        default_factory=list
    )
