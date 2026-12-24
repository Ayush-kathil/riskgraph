# RiskGraph Architecture

## Model scoring layer

```mermaid
flowchart LR
    X[Prepared transaction features] --> L[LightGBM]
    X --> G[Temporal GraphSAGE]
    L --> H[95% weighted component]
    G --> J[5% weighted component]
    H --> E[Hybrid risk score]
    J --> E
    E --> T[Validation-selected threshold]
```

## Investigation layer

```mermaid
flowchart TD
    C[RiskGraphCase] --> R[RiskAssessmentAgent]
    R --> G[GraphInvestigationAgent]
    G --> K[RAGRetrievalAgent]
    K --> I[InvestigationCoordinator]
    I --> O[Unified report and audit events]
    O --> H[Human review]
```

## Temporal graph

The prepared graph contains 590,540 transaction nodes and a nine-slot historical-neighbour matrix. The investigation agent compares card, device, and address fingerprints. Up to three prior neighbours per entity family are retained in the prepared index. A neighbour must precede the target node. These are sampled shared-attribute relationships, not proof of identity or ownership.

## Retrieval

The knowledge base contains 20 text chunks encoded as 384-dimensional vectors. The independent RAG service embeds case-specific queries with `all-MiniLM-L6-v2` and ranks chunks with cosine similarity. The RAG agent aggregates retrieved documents and attaches contextual evidence.

## Application

FastAPI exposes prediction, case registry, and investigation routes. Streamlit reads `RISKGRAPH_API_URL` and runs as a separate process. The current scoring API supports the existing test-node ID range and does not accept arbitrary raw transaction rows.
