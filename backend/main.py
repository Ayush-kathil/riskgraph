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

        return {
            "service": "RiskGraph",
            "model_information": runtime.model_info,
            "node_id_range": {
                "minimum": 501959,
                "maximum": 590539
            },
            "supports_arbitrary_new_transactions": False,
            "human_review_required": True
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
