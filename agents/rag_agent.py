import pandas as pd
from dataclasses import asdict

from .schemas import (
    EvidenceRecord,
    AgentFinding,
    RetrievedSource
)

class RAGRetrievalAgent:

    def __init__(self, retrieval_function):

        self.agent_name = "RAGRetrievalAgent"

        self.retrieve = retrieval_function

        self.top_k_per_query = 2

        self.max_sources_per_case = 6


    # --------------------------------------------------------
    # GENERATE CASE-SPECIFIC QUERIES
    # --------------------------------------------------------

    def generate_queries(self, graph_result):

        queries = []

        relationship_counts = graph_result[
            "graph_summary"
        ]["relationship_counts"]

        # Entity-specific investigation queries.
        for entity_type, count in relationship_counts.items():

            if count > 0:

                queries.append({

                    "query_type": "entity_investigation",

                    "query": (
                        f"How should fraud investigators examine "
                        f"historical transactions sharing {entity_type.lower()} "
                        f"fingerprints, investigate related entities, and "
                        f"identify legitimate alternative explanations?"
                    )

                })

        # Investigation workflow.
        queries.append({

            "query_type": "investigation_workflow",

            "query": (
                "How should an analyst triage a high-risk transaction, "
                "document investigation evidence, and escalate findings "
                "for human review?"
            )

        })

        # Model interpretation.
        queries.append({

            "query_type": "model_interpretation",

            "query": (
                "How should fraud model prediction scores, model agreement, "
                "classification thresholds, and false-positive risks "
                "be interpreted during a transaction investigation?"
            )

        })

        return queries


    # --------------------------------------------------------
    # RETRIEVE KNOWLEDGE
    # --------------------------------------------------------

    def retrieve_case_knowledge(self, case, graph_result):

        queries = self.generate_queries(
            graph_result
        )

        retrieved_by_document = {}

        query_execution_results = []

        for query_item in queries:

            query = query_item["query"]

            query_type = query_item["query_type"]

            retrieved_df = self.retrieve(
                query,
                top_k=self.top_k_per_query
            )

            retrieved_ids = []

            for _, row in retrieved_df.iterrows():

                document_id = str(
                    row["document_id"]
                )

                score = float(
                    row["similarity_score"]
                )

                retrieved_ids.append(document_id)

                if document_id not in retrieved_by_document:

                    retrieved_by_document[document_id] = {

                        "document_id": document_id,

                        "chunk_id": str(
                            row["chunk_id"]
                        ),

                        "title": str(
                            row["title"]
                        ),

                        "similarity_score": score,

                        "source_type": str(
                            row["source_type"]
                        ),

                        "category": str(
                            row["category"]
                        ),

                        "matched_queries": [

                            {

                                "query_type": query_type,

                                "query": query

                            }

                        ]

                    }

                else:

                    existing = retrieved_by_document[
                        document_id
                    ]

                    # Keep the highest observed similarity score.
                    if score > existing["similarity_score"]:

                        existing["similarity_score"] = score

                        existing["chunk_id"] = str(
                            row["chunk_id"]
                        )

                    existing["matched_queries"].append({

                        "query_type": query_type,

                        "query": query

                    })

            query_execution_results.append({

                "query_type": query_type,

                "query": query,

                "retrieved_document_ids": retrieved_ids,

                "retrieved_count": len(retrieved_ids)

            })

        # Rank unique documents by their best retrieval score.
        ranked_sources = sorted(

            retrieved_by_document.values(),

            key=lambda item: item["similarity_score"],

            reverse=True

        )

        ranked_sources = ranked_sources[
            :self.max_sources_per_case
        ]

        return ranked_sources, query_execution_results


    # --------------------------------------------------------
    # PROCESS ONE CASE
    # --------------------------------------------------------

    def process_case(self, case, graph_result):

        retrieved_sources, query_results = (
            self.retrieve_case_knowledge(
                case,
                graph_result
            )
        )

        # Make the operation safe to rerun.
        case.evidence = [

            item for item in case.evidence

            if item.source != "RAG_KNOWLEDGE_BASE"

        ]

        case.findings = [

            item for item in case.findings

            if item.agent_name != self.agent_name

        ]

        case.retrieved_knowledge = []

        evidence_ids = []

        # ----------------------------------------------------
        # ATTACH SOURCES TO CASE
        # ----------------------------------------------------

        for source in retrieved_sources:

            retrieved_object = RetrievedSource(

                document_id=source["document_id"],

                chunk_id=source["chunk_id"],

                title=source["title"],

                similarity_score=float(
                    source["similarity_score"]
                ),

                source_type=source["source_type"]

            )

            case.retrieved_knowledge.append(
                retrieved_object
            )

            evidence_id = (

                f"EVID-{case.case_id}-RAG-"
                f"{source['document_id']}"

            )

            evidence_ids.append(
                evidence_id
            )

            evidence = EvidenceRecord(

                evidence_id=evidence_id,

                source="RAG_KNOWLEDGE_BASE",

                evidence_type="retrieved_investigation_guidance",

                description=(

                    f"Retrieved document {source['document_id']}: "
                    f"{source['title']}. "
                    f"Retrieval similarity score: "
                    f"{source['similarity_score']:.4f}. "
                    f"Source type: {source['source_type']}."

                ),

                observed_at_node=case.transaction["node_id"],

                supports="contextual_investigation_guidance",

                limitations=(

                    "Retrieved knowledge provides context, not "
                    "transaction-specific proof. Similarity scores "
                    "are relevance indicators, not confidence "
                    "probabilities. Illustrative guidance is not "
                    "an approved institutional fraud policy."

                )

            )

            case.evidence.append(
                evidence
            )

        # ----------------------------------------------------
        # GENERATE AGENT FINDING
        # ----------------------------------------------------

        if retrieved_sources:

            source_titles = [

                source["title"]

                for source in retrieved_sources

            ]

            finding_text = (

                f"Retrieved {len(retrieved_sources)} unique knowledge "
                f"sources for this investigation. Relevant topics include: "
                f"{', '.join(source_titles)}. "
                f"The retrieved material provides contextual guidance "
                f"for interpreting graph relationships, model predictions, "
                f"and investigation procedures. It does not independently "
                f"confirm fraudulent activity."

            )

            confidence_label = "knowledge_retrieval_completed"

        else:

            finding_text = (

                "No relevant knowledge documents were retrieved. "
                "The investigation should continue using available "
                "model and graph evidence."

            )

            confidence_label = "no_knowledge_retrieved"

        finding = AgentFinding(

            agent_name=self.agent_name,

            finding=finding_text,

            evidence_ids=evidence_ids,

            confidence_label=confidence_label,

            uncertainty=(

                "Retrieval relevance is dependent on the knowledge "
                "base, embedding model, and query formulation. "
                "Retrieved content must be checked against its source."

            )

        )

        case.findings.append(
            finding
        )

        case.investigation_status = "knowledge_retrieved"

        return {

            "case_id": case.case_id,

            "queries_executed": query_results,

            "retrieved_sources": retrieved_sources,

            "finding": asdict(finding),

            "retrieved_count": len(retrieved_sources)

        }
