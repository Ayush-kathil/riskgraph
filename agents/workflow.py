from typing import TypedDict, Dict, Any, List
from datetime import datetime, timezone


class InvestigationState(TypedDict, total=False):
    risk_case: Any
    risk_assessment_result: Dict[str, Any]
    graph_investigation_result: Dict[str, Any]
    rag_retrieval_result: Dict[str, Any]
    final_report: Dict[str, Any]
    audit_trail: List[Dict[str, Any]]


def build_investigation_workflow(
    risk_agent,
    graph_agent,
    rag_agent
):
    """
    Build the standalone RiskGraph investigation workflow.

    Agents are injected explicitly. This module does not require
    Kaggle notebook globals.
    """

    def risk_assessment_node(state):

        case = state["risk_case"]

        result = risk_agent.assess_case(case)

        event = {
            "node": "risk_assessment",
            "agent": "RiskAssessmentAgent",
            "status": "completed",
            "timestamp_utc": datetime.now(
                timezone.utc
            ).isoformat()
        }

        return {
            "risk_assessment_result": result,
            "audit_trail": (
                state.get("audit_trail", []) + [event]
            )
        }

    def graph_investigation_node(state):

        case = state["risk_case"]

        result = graph_agent.investigate_case(case)

        event = {
            "node": "graph_investigation",
            "agent": "GraphInvestigationAgent",
            "status": "completed",
            "timestamp_utc": datetime.now(
                timezone.utc
            ).isoformat()
        }

        return {
            "graph_investigation_result": result,
            "audit_trail": (
                state.get("audit_trail", []) + [event]
            )
        }

    def rag_retrieval_node(state):

        case = state["risk_case"]

        graph_result = state[
            "graph_investigation_result"
        ]

        result = rag_agent.process_case(
            case,
            graph_result
        )

        event = {
            "node": "rag_retrieval",
            "agent": "RAGRetrievalAgent",
            "status": "completed",
            "timestamp_utc": datetime.now(
                timezone.utc
            ).isoformat()
        }

        return {
            "rag_retrieval_result": result,
            "audit_trail": (
                state.get("audit_trail", []) + [event]
            )
        }

    # ORIGINAL INVESTIGATION COORDINATOR
    # Its indentation is applied during source insertion.
    def investigation_coordinator_node(
        state: InvestigationState
    ):

        case = state["risk_case"]

        risk_result = state[
            "risk_assessment_result"
        ]

        graph_result = state[
            "graph_investigation_result"
        ]

        rag_result = state[
            "rag_retrieval_result"
        ]

        risk = risk_result[
            "risk_assessment"
        ]

        graph = graph_result[
            "graph_summary"
        ]

        # --------------------------------------------------------
        # A. COMBINE MODEL EVIDENCE
        # --------------------------------------------------------

        hybrid_alert = risk["hybrid_alert"]

        lightgbm_alert = risk["lightgbm_alert"]

        graphsage_alert = risk["graphsage_alert"]

        model_agreement = risk["model_agreement"]

        # --------------------------------------------------------
        # B. COMBINE GRAPH EVIDENCE
        # --------------------------------------------------------

        total_graph_neighbours = graph[
            "matched_historical_neighbours"
        ]

        relationship_counts = graph[
            "relationship_counts"
        ]

        connected_entity_types = graph[
            "connected_entity_types"
        ]

        multi_entity_neighbours = graph[
            "multi_entity_neighbours"
        ]

        # --------------------------------------------------------
        # C. COMBINE KNOWLEDGE EVIDENCE
        # --------------------------------------------------------

        retrieved_sources = rag_result[
            "retrieved_sources"
        ]

        retrieved_document_ids = [

            source["document_id"]

            for source in retrieved_sources

        ]

        # --------------------------------------------------------
        # D. DETERMINE REVIEW ACTION
        # --------------------------------------------------------

        if hybrid_alert and total_graph_neighbours > 0:

            recommendation = (
                "prioritize_for_human_review_with_graph_context"
            )

            case_status = "ready_for_human_review"

        elif hybrid_alert:

            recommendation = (
                "prioritize_for_human_review"
            )

            case_status = "ready_for_human_review"

        else:

            recommendation = (
                "standard_review_or_monitoring"
            )

            case_status = "investigation_summary_complete"

        # --------------------------------------------------------
        # E. GENERATE UNIFIED CASE SUMMARY
        # --------------------------------------------------------

        unified_summary = {

            "case_id": case.case_id,

            "model_assessment": {

                "lightgbm_score": case.model_scores[
                    "lightgbm"
                ],

                "graphsage_score": case.model_scores[
                    "graphsage"
                ],

                "hybrid_score": case.model_scores[
                    "hybrid"
                ],

                "hybrid_threshold": case.model_thresholds[
                    "hybrid"
                ],

                "lightgbm_alert": lightgbm_alert,

                "graphsage_alert": graphsage_alert,

                "hybrid_alert": hybrid_alert,

                "model_agreement": model_agreement,

                "risk_band": risk["risk_band"]

            },

            "graph_assessment": {

                "historical_neighbours": total_graph_neighbours,

                "card_relationships": relationship_counts[
                    "CARD"
                ],

                "device_relationships": relationship_counts[
                    "DEVICE"
                ],

                "address_relationships": relationship_counts[
                    "ADDRESS"
                ],

                "connected_entity_types": connected_entity_types,

                "multi_entity_neighbours": multi_entity_neighbours,

                "temporal_validation_passed": graph[
                    "temporal_validation_passed"
                ]

            },

            "knowledge_assessment": {

                "sources_retrieved": len(
                    retrieved_sources
                ),

                "document_ids": retrieved_document_ids,

                "retrieval_completed": (
                    len(retrieved_sources) > 0
                )

            },

            "investigation_recommendation": recommendation,

            "investigation_status": case_status,

            "fraud_confirmed": False,

            "human_review_required": bool(
                hybrid_alert
            ),

            "limitations": [

                "Model predictions are not confirmed fraud.",

                "Graph relationships represent shared fingerprints, "
                "not verified identity or ownership.",

                "RAG documents provide context, not independent transaction proof.",

                "The current agents use deterministic rules rather than "
                "LLM-based autonomous reasoning.",

                "Final case disposition requires appropriate human review."

            ]

        }

        case.investigation_status = case_status

        case.recommended_action = recommendation

        event = {

            "node": "investigation_coordinator",

            "agent": "InvestigationCoordinator",

            "status": "completed",

            "timestamp_utc": datetime.now(
                timezone.utc
            ).isoformat()

        }

        print(
            f"[LangGraph] Investigation completed: "
            f"{case.case_id}"
        )

        return {

            "final_report": unified_summary,

            "audit_trail": (
                state.get("audit_trail", []) + [event]
            )

        }

    from langgraph.graph import StateGraph, START, END

    workflow = StateGraph(InvestigationState)

    workflow.add_node(
        "risk_assessment",
        risk_assessment_node
    )

    workflow.add_node(
        "graph_investigation",
        graph_investigation_node
    )

    workflow.add_node(
        "rag_retrieval",
        rag_retrieval_node
    )

    workflow.add_node(
        "investigation_coordinator",
        investigation_coordinator_node
    )

    workflow.add_edge(
        START,
        "risk_assessment"
    )

    workflow.add_edge(
        "risk_assessment",
        "graph_investigation"
    )

    workflow.add_edge(
        "graph_investigation",
        "rag_retrieval"
    )

    workflow.add_edge(
        "rag_retrieval",
        "investigation_coordinator"
    )

    workflow.add_edge(
        "investigation_coordinator",
        END
    )

    return workflow.compile()
