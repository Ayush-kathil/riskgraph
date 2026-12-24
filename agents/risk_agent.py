import numpy as np
from dataclasses import asdict
from .schemas import EvidenceRecord, AgentFinding

class RiskAssessmentAgent:

    def __init__(self):

        self.agent_name = "RiskAssessmentAgent"

        # These are prototype diagnostic bands, not
        # institution-approved fraud decision thresholds.
        self.score_bands = {
            "very_high": 0.90,
            "high": 0.70,
            "moderate": 0.40
        }

        # Diagnostic score-agreement thresholds.
        self.agreement_tolerance = 0.10
        self.moderate_difference_tolerance = 0.25

    def assess_case(self, case):

        scores = case.model_scores
        thresholds = case.model_thresholds

        lgb_score = scores["lightgbm"]
        graph_score = scores["graphsage"]
        hybrid_score = scores["hybrid"]

        hybrid_threshold = thresholds["hybrid"]
        lgb_threshold = thresholds["lightgbm"]
        graph_threshold = thresholds["graphsage"]


        for name, score in scores.items():

            if not np.isfinite(score) or not 0 <= score <= 1:

                raise ValueError(
                    f"Invalid {name} score for {case.case_id}: {score}"
                )


        lgb_alert = lgb_score >= lgb_threshold

        graph_alert = graph_score >= graph_threshold

        hybrid_alert = hybrid_score >= hybrid_threshold


        score_difference = abs(
            lgb_score - graph_score
        )

        if score_difference <= self.agreement_tolerance:

            agreement_status = "close_model_agreement"

        elif score_difference <= self.moderate_difference_tolerance:

            agreement_status = "moderate_model_difference"

        else:

            agreement_status = "substantial_model_difference"


        if hybrid_score >= self.score_bands["very_high"]:

            risk_band = "very_high_model_score"

        elif hybrid_score >= self.score_bands["high"]:

            risk_band = "high_model_score"

        elif hybrid_score >= self.score_bands["moderate"]:

            risk_band = "moderate_model_score"

        elif hybrid_alert:

            risk_band = "above_validation_threshold"

        else:

            risk_band = "below_validation_threshold"


        if hybrid_alert and lgb_alert and graph_alert:

            recommendation = "prioritize_for_human_review"

            explanation = (
                "The hybrid score exceeds its validation-selected "
                "threshold, and both individual model scores exceed "
                "their respective validation-selected thresholds."
            )

        elif hybrid_alert:

            recommendation = "review_model_disagreement"

            explanation = (
                "The hybrid score exceeds its validation-selected "
                "threshold, but the individual model alerts are not "
                "fully aligned. Additional investigation is required."
            )

        else:

            recommendation = "standard_review_or_monitoring"

            explanation = (
                "The hybrid score is below its validation-selected "
                "threshold. This does not establish that the transaction "
                "is legitimate."
            )


        evidence_records = []

        evidence_definitions = [

            (
                "LIGHTGBM",
                lgb_score,
                lgb_threshold,
                lgb_alert
            ),

            (
                "GRAPHSAGE",
                graph_score,
                graph_threshold,
                graph_alert
            ),

            (
                "HYBRID",
                hybrid_score,
                hybrid_threshold,
                hybrid_alert
            )

        ]

        evidence_ids = []

        for name, score, threshold, alert in evidence_definitions:

            evidence_id = (
                f"EVID-{case.case_id}-{name}"
            )

            evidence_ids.append(evidence_id)

            evidence_records.append(

                EvidenceRecord(

                    evidence_id=evidence_id,

                    source=f"{name}_MODEL",

                    evidence_type="model_prediction",

                    description=(
                        f"{name} model score={score:.6f}; "
                        f"validation-selected threshold={threshold:.6f}; "
                        f"threshold_exceeded={alert}."
                    ),

                    observed_at_node=case.transaction["node_id"],

                    supports="model_signal_only",

                    limitations=(
                        "A model score is not independently verified "
                        "fraud evidence. Model scores may not be calibrated "
                        "probabilities."
                    )

                )

            )


        agreement_evidence_id = (
            f"EVID-{case.case_id}-MODEL-AGREEMENT"
        )

        evidence_ids.append(
            agreement_evidence_id
        )

        evidence_records.append(

            EvidenceRecord(

                evidence_id=agreement_evidence_id,

                source="MODEL_COMPARISON",

                evidence_type="model_agreement",

                description=(
                    f"Absolute difference between LightGBM and "
                    f"GraphSAGE scores is {score_difference:.6f}. "
                    f"Agreement classification: {agreement_status}."
                ),

                observed_at_node=case.transaction["node_id"],

                supports="model_consistency_signal",

                limitations=(
                    "Agreement between models does not establish "
                    "that their predictions are correct."
                )

            )

        )


        finding_text = (
            f"Hybrid model score: {hybrid_score:.6f}. "
            f"LightGBM threshold exceeded: {lgb_alert}. "
            f"GraphSAGE threshold exceeded: {graph_alert}. "
            f"Hybrid threshold exceeded: {hybrid_alert}. "
            f"Model agreement: {agreement_status}. "
            f"Review priority: {risk_band}. "
            f"Recommendation: {recommendation}. "
            f"{explanation}"
        )

        finding = AgentFinding(

            agent_name=self.agent_name,

            finding=finding_text,

            evidence_ids=evidence_ids,

            confidence_label=agreement_status,

            uncertainty=(
                "This assessment uses predictive model scores only. "
                "Transaction-level graph evidence and external verification "
                "have not yet been incorporated."
            )

        )


        case.evidence.extend(
            evidence_records
        )

        case.findings.append(
            finding
        )

        case.investigation_status = "risk_assessed"

        case.recommended_action = recommendation

        # Structured agent output.
        return {

            "case_id": case.case_id,

            "risk_assessment": {

                "risk_band": risk_band,

                "lightgbm_alert": bool(lgb_alert),

                "graphsage_alert": bool(graph_alert),

                "hybrid_alert": bool(hybrid_alert),

                "model_score_difference": float(
                    score_difference
                ),

                "model_agreement": agreement_status,

                "recommendation": recommendation,

                "explanation": explanation

            },

            "finding": asdict(finding),

            "evidence": [
                asdict(item)
                for item in evidence_records
            ]

        }
