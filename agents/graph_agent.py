import numpy as np
import pandas as pd
from dataclasses import asdict

from .schemas import EvidenceRecord, AgentFinding
from .entity_config import ENTITY_FEATURES

def make_fingerprint(row, columns):

    values = []
    has_valid_value = False

    for column in columns:

        value = row[column]

        if pd.isna(value):

            values.append(None)

        else:

            if isinstance(value, np.generic):
                value = value.item()

            values.append(value)

            has_valid_value = True

    # Avoid linking transactions solely because
    # all their entity attributes are missing.
    if not has_valid_value:
        return None

    return tuple(values)


def fingerprints_match(row_a, row_b, columns):

    fingerprint_a = make_fingerprint(
        row_a,
        columns
    )

    fingerprint_b = make_fingerprint(
        row_b,
        columns
    )

    if fingerprint_a is None or fingerprint_b is None:
        return False

    return fingerprint_a == fingerprint_b


class GraphInvestigationAgent:

    def __init__(
        self,
        graph_data,
        neighbours,
        entity_features
    ):

        self.agent_name = "GraphInvestigationAgent"

        self.graph_data = graph_data

        self.neighbours = neighbours

        self.entity_features = entity_features

    def investigate_case(self, case):

        target_node = int(
            case.transaction["node_id"]
        )

        if not 0 <= target_node < len(self.graph_data):

            raise IndexError(
                f"Invalid transaction node: {target_node}"
            )

        target_row = self.graph_data.iloc[
            target_node
        ]


        raw_neighbours = self.neighbours[
            target_node
        ]

        historical_neighbours = [
            int(node)
            for node in raw_neighbours
            if node >= 0
        ]


        for neighbour_id in historical_neighbours:

            if neighbour_id >= target_node:

                raise ValueError(
                    f"Future neighbour detected: "
                    f"{neighbour_id} -> {target_node}"
                )


        neighbour_records = []

        relationship_counts = {

            "CARD": 0,

            "DEVICE": 0,

            "ADDRESS": 0

        }

        target_time = (
            target_row["TransactionDT"]
            if "TransactionDT" in self.graph_data.columns
            else None
        )

        for neighbour_id in historical_neighbours:

            neighbour_row = self.graph_data.iloc[
                neighbour_id
            ]

            matched_types = []

            for entity_type, columns in self.entity_features.items():

                if fingerprints_match(
                    target_row,
                    neighbour_row,
                    columns
                ):

                    matched_types.append(
                        entity_type
                    )

                    relationship_counts[entity_type] += 1

            # Only retain confirmed fingerprint matches.
            if not matched_types:
                continue

            time_gap = None

            if (
                target_time is not None
                and "TransactionDT" in self.graph_data.columns
            ):

                neighbour_time = neighbour_row[
                    "TransactionDT"
                ]

                if pd.notna(target_time) and pd.notna(neighbour_time):

                    time_gap = float(
                        target_time - neighbour_time
                    )

                    if time_gap < 0:

                        raise ValueError(
                            "Temporal ordering violation detected."
                        )

            neighbour_records.append({

                "neighbour_node_id": int(neighbour_id),

                "relation_types": matched_types,

                "historical": True,

                "relative_time_gap": time_gap

            })

        # ----------------------------------------------------
        # D. ANALYSE RELATIONSHIP PATTERNS
        # ----------------------------------------------------

        total_neighbours = len(
            neighbour_records
        )

        connected_entity_types = [

            entity_type

            for entity_type, count in relationship_counts.items()

            if count > 0

        ]

        multi_entity_neighbours = [

            record

            for record in neighbour_records

            if len(record["relation_types"]) > 1

        ]


        evidence_records = []

        evidence_ids = []

        for entity_type, count in relationship_counts.items():

            evidence_id = (
                f"EVID-{case.case_id}-{entity_type}"
            )

            evidence_ids.append(evidence_id)

            if count > 0:

                description = (
                    f"The transaction has {count} sampled historical "
                    f"neighbour(s) sharing the {entity_type} fingerprint."
                )

                supports = "observed_entity_relationship"

            else:

                description = (
                    f"No matching {entity_type} relationship was found "
                    f"among the sampled historical neighbours."
                )

                supports = "no_sampled_relationship_observed"

            evidence_records.append(

                EvidenceRecord(

                    evidence_id=evidence_id,

                    source="TEMPORAL_TRANSACTION_GRAPH",

                    evidence_type=f"{entity_type.lower()}_relationship",

                    description=description,

                    observed_at_node=target_node,

                    supports=supports,

                    limitations=(
                        "This analysis uses the prepared historical "
                        "neighbour index, which retains at most three "
                        "prior neighbours per entity type. Counts are "
                        "not exhaustive entity frequencies."
                    )

                )

            )


        graph_evidence_id = (
            f"EVID-{case.case_id}-GRAPH-SUMMARY"
        )

        evidence_ids.append(graph_evidence_id)

        graph_description = (

            f"Inspected {len(historical_neighbours)} indexed historical "
            f"neighbour slots and identified {total_neighbours} "
            f"matching historical relationships. "
            f"Connected entity types: "
            f"{connected_entity_types}. "
            f"Multi-entity neighbours: "
            f"{len(multi_entity_neighbours)}. "
            f"Future-neighbour checks passed."

        )

        evidence_records.append(

            EvidenceRecord(

                evidence_id=graph_evidence_id,

                source="TEMPORAL_TRANSACTION_GRAPH",

                evidence_type="graph_investigation_summary",

                description=graph_description,

                observed_at_node=target_node,

                supports="historical_relationship_analysis",

                limitations=(
                    "Graph relationships indicate shared constructed "
                    "fingerprints, not verified common ownership or fraud."
                )

            )

        )


        if total_neighbours == 0:

            finding_text = (
                "No matching historical neighbours were identified "
                "in the prepared neighbour index. This does not establish "
                "that the transaction is legitimate."
            )

            confidence_label = "limited_graph_evidence"

        else:

            finding_text = (

                f"Identified {total_neighbours} matching historical "
                f"neighbour relationships. "
                f"Card relationships: {relationship_counts['CARD']}. "
                f"Device relationships: {relationship_counts['DEVICE']}. "
                f"Address relationships: {relationship_counts['ADDRESS']}. "
                f"Multi-entity neighbours: "
                f"{len(multi_entity_neighbours)}. "
                f"Further review of these relationships is recommended."

            )

            confidence_label = "observed_graph_relationships"

        finding = AgentFinding(

            agent_name=self.agent_name,

            finding=finding_text,

            evidence_ids=evidence_ids,

            confidence_label=confidence_label,

            uncertainty=(
                "The graph identifies shared entity fingerprints. "
                "It does not independently establish identity, ownership, "
                "fraudulent intent, or transaction illegitimacy."
            )

        )


        case.evidence.extend(
            evidence_records
        )

        case.findings.append(
            finding
        )

        case.investigation_status = "graph_investigated"


        return {

            "case_id": case.case_id,

            "target_node": target_node,

            "graph_summary": {

                "indexed_historical_neighbours": len(
                    historical_neighbours
                ),

                "matched_historical_neighbours": total_neighbours,

                "relationship_counts": relationship_counts,

                "connected_entity_types": connected_entity_types,

                "multi_entity_neighbours": len(
                    multi_entity_neighbours
                ),

                "temporal_validation_passed": True

            },

            "historical_neighbours": neighbour_records,

            "finding": asdict(finding),

            "evidence": [

                asdict(item)

                for item in evidence_records

            ]

        }
