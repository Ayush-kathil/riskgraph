import json
import os
import copy
from pathlib import Path
from dataclasses import asdict, fields
from threading import RLock

import joblib
import numpy as np

from agents.schemas import (
    RiskGraphCase,
    EvidenceRecord,
    AgentFinding,
    RetrievedSource
)

from agents.risk_agent import (
    RiskAssessmentAgent
)

from agents.graph_agent import (
    GraphInvestigationAgent
)

from agents.rag_agent import (
    RAGRetrievalAgent
)

from agents.rag_service import (
    RAGKnowledgeBase
)

from agents.workflow import (
    build_investigation_workflow
)


ROOT = Path(__file__).resolve().parents[1]

MODEL_DIR = ROOT / "artifacts" / "models"
GRAPH_DIR = ROOT / "artifacts" / "graph"
RAG_DIR = ROOT / "artifacts" / "rag"
CASE_DIR = ROOT / "artifacts" / "cases"

CASE_PATH = CASE_DIR / "riskgraph_investigation_cases.json"

NODE_MIN = 501959
NODE_MAX = 590539


def to_native(value):

    if isinstance(value, dict):
        return {
            str(k): to_native(v)
            for k, v in value.items()
        }

    if isinstance(value, (list, tuple)):
        return [to_native(v) for v in value]

    if isinstance(value, np.ndarray):
        return value.tolist()

    if isinstance(value, np.generic):
        return value.item()

    if hasattr(value, "isoformat"):
        try:
            return value.isoformat()
        except Exception:
            pass

    return value


def restore_case(payload):

    payload = dict(payload)

    allowed = {
        item.name for item in fields(RiskGraphCase)
    }

    payload = {
        key: value
        for key, value in payload.items()
        if key in allowed
    }

    payload["evidence"] = [
        EvidenceRecord(**item)
        for item in payload.get("evidence", [])
    ]

    payload["findings"] = [
        AgentFinding(**item)
        for item in payload.get("findings", [])
    ]

    payload["retrieved_knowledge"] = [
        RetrievedSource(**item)
        for item in payload.get("retrieved_knowledge", [])
    ]

    return RiskGraphCase(**payload)


class RiskGraphRuntime:

    def __init__(self, embedding_model=None):

        self._lock = RLock()

        # ------------------------------------------------
        # MODEL SERVICE
        # ------------------------------------------------

        from backend.model_service import (
            predict_riskgraph_node,
            predict_riskgraph_nodes,
            get_model_info
        )

        self.predict_node = predict_riskgraph_node
        self.predict_nodes = predict_riskgraph_nodes
        self.model_info_function = get_model_info

        self.model_info = to_native(
            get_model_info()
        )

        # ------------------------------------------------
        # GRAPH AGENT
        # ------------------------------------------------

        graph_frame_path = (
            GRAPH_DIR / "graph_entity_frame.joblib"
        )

        neighbour_path = (
            GRAPH_DIR / "past_neighbor_matrix.npy"
        )

        entity_path = (
            GRAPH_DIR / "entity_features.json"
        )

        for path in [
            graph_frame_path,
            neighbour_path,
            entity_path
        ]:
            if not path.exists():
                raise FileNotFoundError(path)

        graph_data = joblib.load(graph_frame_path)

        neighbours = np.load(
            neighbour_path,
            mmap_mode="r"
        )

        with open(entity_path, encoding="utf-8") as f:
            entity_features = json.load(f)

        if len(graph_data) != 590540:
            raise ValueError("Invalid graph row count.")

        if neighbours.shape != (590540, 9):
            raise ValueError("Invalid neighbour matrix.")

        self.graph_agent = GraphInvestigationAgent(
            graph_data=graph_data,
            neighbours=neighbours,
            entity_features=entity_features
        )

        # ------------------------------------------------
        # RAG
        # ------------------------------------------------

        self.knowledge_base = RAGKnowledgeBase(
            artifact_dir=RAG_DIR
        )

        if embedding_model is not None:
            self.knowledge_base.embedding_model = (
                embedding_model
            )

        self.rag_agent = RAGRetrievalAgent(
            retrieval_function=self.knowledge_base.retrieve
        )

        # ------------------------------------------------
        # RISK ASSESSMENT
        # ------------------------------------------------

        self.risk_agent = RiskAssessmentAgent()

        # ------------------------------------------------
        # LANGGRAPH
        # ------------------------------------------------

        self.workflow = build_investigation_workflow(
            risk_agent=self.risk_agent,
            graph_agent=self.graph_agent,
            rag_agent=self.rag_agent
        )

        # ------------------------------------------------
        # CASE REGISTRY
        # ------------------------------------------------

        if not CASE_PATH.exists():
            raise FileNotFoundError(CASE_PATH)

        with open(CASE_PATH, encoding="utf-8") as f:
            raw_cases = json.load(f)

        if isinstance(raw_cases, dict):
            raw_cases = (
                raw_cases.get("cases")
                or raw_cases.get("riskgraph_cases")
                or []
            )

        self.cases = {}

        for item in raw_cases:

            case = restore_case(item)

            if case.transaction.get(
                "fraud_label_exposed_to_agents"
            ) is not False:
                raise ValueError(
                    f"Fraud label safeguard failed: {case.case_id}"
                )

            forbidden = {
                "isFraud",
                "fraud_label",
                "actual_fraud"
            }

            if forbidden.intersection(case.transaction):
                raise ValueError(
                    f"Label leakage in {case.case_id}"
                )

            self.cases[case.case_id] = case

        if not self.cases:
            raise ValueError("No investigation cases loaded.")

        # ------------------------------------------------
        # SAVED REPORTS
        # ------------------------------------------------

        self.saved_reports = {}

        report_candidates = [
            CASE_DIR / "independent_workflow_results" /
            "investigation_results.json",

            CASE_DIR / "Gemini_LLM_Reports" /
            "gemini_investigation_reports.json"
        ]

        for path in report_candidates:

            if not path.exists():
                continue

            with open(path, encoding="utf-8") as f:
                data = json.load(f)

            if isinstance(data, list):

                for item in data:
                    if item.get("case_id"):
                        self.saved_reports[
                            str(item["case_id"])
                        ] = item

            elif isinstance(data, dict):

                if "case_id" in data:
                    self.saved_reports[
                        str(data["case_id"])
                    ] = data

                else:
                    for key, value in data.items():
                        self.saved_reports[str(key)] = value

    def predict(self, node_id):

        node_id = int(node_id)

        if not NODE_MIN <= node_id <= NODE_MAX:
            raise ValueError(
                f"Node ID must be between {NODE_MIN} and {NODE_MAX}."
            )

        with self._lock:
            result = self.predict_node(node_id)

        return to_native(result)

    def list_cases(self):

        output = []

        for case in self.cases.values():

            scores = case.model_scores

            output.append({
                "case_id": case.case_id,
                "node_id": case.transaction["node_id"],
                "hybrid_score": scores["hybrid"],
                "lightgbm_score": scores["lightgbm"],
                "graphsage_score": scores["graphsage"],
                "status": case.investigation_status,
                "recommended_action": case.recommended_action,
                "fraud_confirmed": False,
                "human_review_required": True
            })

        return to_native(output)

    def investigate(self, case_id):

        case_id = str(case_id)

        if case_id not in self.cases:
            raise KeyError(case_id)

        # Never mutate the baseline case registry.
        case = copy.deepcopy(
            self.cases[case_id]
        )

        with self._lock:

            result = self.workflow.invoke({
                "risk_case": case,
                "audit_trail": []
            })

        return to_native({
            "case_id": case_id,
            "final_report": result["final_report"],
            "graph_investigation": (
                result["graph_investigation_result"]
            ),
            "rag_retrieval": (
                result["rag_retrieval_result"]
            ),
            "risk_assessment": (
                result["risk_assessment_result"]
            ),
            "audit_trail": result["audit_trail"],
            "evidence": [
                asdict(item) for item in case.evidence
            ],
            "findings": [
                asdict(item) for item in case.findings
            ],
            "fraud_confirmed": False,
            "human_review_required": (
                result["final_report"]["human_review_required"]
            )
        })

    def get_report(self, case_id):

        case_id = str(case_id)

        if case_id not in self.cases:
            raise KeyError(case_id)

        if case_id in self.saved_reports:

            return to_native({
                "case_id": case_id,
                "report_type": "saved_investigation_report",
                "report": self.saved_reports[case_id],
                "fraud_confirmed": False
            })

        # Fall back to a reproducible investigation report.
        report = self.investigate(case_id)

        return to_native({
            "case_id": case_id,
            "report_type": "deterministic_investigation_report",
            "report": report,
            "fraud_confirmed": False
        })
