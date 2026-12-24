from pathlib import Path
import threading

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .runtime import RiskGraphRuntime


app = FastAPI(
    title="RiskGraph API",
    description=(
        "Research prototype for hybrid transaction fraud-risk "
        "assessment and evidence-oriented investigation."
    ),
    version="1.0.0"
)

_runtime = None
_runtime_lock = threading.Lock()


def get_runtime():

    global _runtime

    if _runtime is None:

        with _runtime_lock:

            if _runtime is None:
                _runtime = RiskGraphRuntime()

    return _runtime


class PredictionRequest(BaseModel):

    node_id: int = Field(
        ...,
        ge=501959,
        le=590539,
        description="Existing test transaction node ID."
    )


class InvestigationRequest(BaseModel):

    case_id: str = Field(
        ...,
        min_length=1,
        max_length=100
    )


@app.get("/health")
def health_check():

    try:
        runtime = get_runtime()

        return {
            "status": "healthy",
            "service": "RiskGraph API",
            "version": "1.0.0",
            "model_service_loaded": True,
            "agents_loaded": True,
            "workflow_loaded": True,
            "registered_cases": len(runtime.cases)
        }

    except Exception as exc:

        raise HTTPException(
            status_code=503,
            detail=f"Runtime initialization failed: {str(exc)}"
        )


@app.get("/model-info")
def model_information():

    try:

        runtime = get_runtime()
        runtime_info = dict(runtime.model_info or {})

        test_metrics = {
            "LightGBM": {
                "roc_auc": 0.8953621759134764,
                "pr_auc": 0.5425596666715478,
                "precision": 0.6472678809418037,
                "recall": 0.4725916315277327,
                "f1": 0.5463067116610424
            },

            "Temporal_GraphSAGE": {
                "roc_auc": 0.869239,
                "pr_auc": 0.398441,
                "precision": 0.392835,
                "recall": 0.416153,
                "f1": 0.404158,
                "parameters": 126525
            },

            "Hybrid_Model": {
                "roc_auc": 0.903417,
                "pr_auc": 0.555157,
                "precision": 0.637991,
                "recall": 0.473889,
                "f1": 0.543830,
                "lightgbm_weight": 0.95,
                "graphsage_weight": 0.05
            }
        }

        return {
            "service": "RiskGraph",
            "project": "RiskGraph",

            # Existing runtime metadata.
            "model_information": runtime_info,

            # Structure expected by the dashboard.
            "models": test_metrics,

            # Explicit experiment provenance.
            "test_set_metrics": test_metrics,
            "metrics_split": "Chronological held-out test set",
            "test_transactions": 88581,

            "model_weights": runtime_info.get(
                "model_weights",
                {"lightgbm": 0.95, "graphsage": 0.05}
            ),

            "hybrid_threshold": runtime_info.get(
                "threshold",
                0.16000469545344637
            ),

            "threshold": runtime_info.get(
                "threshold",
                0.16000469545344637
            ),

            "node_id_range": {
                "minimum": 501959,
                "maximum": 590539
            },

            "supports_arbitrary_new_transactions": False,
            "human_review_required": True,
            "fraud_confirmation_enabled": False
        }

    except Exception as exc:

        raise HTTPException(
            status_code=503,
            detail=str(exc)
        )


@app.post("/predict")
def predict_transaction(request: PredictionRequest):

    try:
        runtime = get_runtime()

        prediction = runtime.predict(
            request.node_id
        )

        return {
            "node_id": request.node_id,
            "prediction": prediction,
            "fraud_confirmed": False,
            "human_review_required": True,
            "disclaimer": (
                "This is a model-generated risk estimate, "
                "not a confirmed fraud determination."
            )
        }

    except ValueError as exc:

        raise HTTPException(
            status_code=422,
            detail=str(exc)
        )

    except Exception as exc:

        raise HTTPException(
            status_code=500,
            detail=str(exc)
        )


@app.get("/cases")
def get_cases():

    try:
        return {
            "count": len(get_runtime().cases),
            "cases": get_runtime().list_cases()
        }

    except Exception as exc:

        raise HTTPException(
            status_code=503,
            detail=str(exc)
        )


@app.post("/investigate")
def investigate_case(request: InvestigationRequest):

    try:

        result = get_runtime().investigate(
            request.case_id
        )

        return result

    except KeyError:

        raise HTTPException(
            status_code=404,
            detail=f"Case not found: {request.case_id}"
        )

    except Exception as exc:

        raise HTTPException(
            status_code=500,
            detail=str(exc)
        )


@app.get("/reports/{case_id}")
def get_investigation_report(case_id: str):

    try:

        return get_runtime().get_report(case_id)

    except KeyError:

        raise HTTPException(
            status_code=404,
            detail=f"Case not found: {case_id}"
        )

    except Exception as exc:

        raise HTTPException(
            status_code=500,
            detail=str(exc)
        )
