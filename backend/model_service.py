from pathlib import Path
from datetime import datetime, timezone
import json
import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F


ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "artifacts" / "models"
GRAPH_DIR = ROOT / "artifacts" / "graph"

DEVICE = torch.device("cpu")

TEST_START = 501959
TEST_END = 590540
TOTAL_NODES = 590540

# ------------------------------------------------------------
# Temporal GraphSAGE architecture (original implementation)
# ------------------------------------------------------------

class TemporalGraphSAGE(nn.Module):

    def __init__(
        self,
        numerical_dim,
        categorical_cardinalities,
        embedding_dim=4,
        hidden_dim=128,
        output_dim=64,
        dropout=0.25
    ):
        super().__init__()

        self.embeddings = nn.ModuleList([
            nn.Embedding(
                num_embeddings=size,
                embedding_dim=embedding_dim,
                padding_idx=0
            )
            for size in categorical_cardinalities
        ])

        self.input_dim = (
            numerical_dim
            + len(categorical_cardinalities) * embedding_dim
        )

        self.fc1 = nn.Linear(self.input_dim * 2, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim * 2, output_dim)

        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(output_dim, 1)

    def encode_features(self, numerical, categorical):

        embeddings = [
            layer(categorical[..., idx])
            for idx, layer in enumerate(self.embeddings)
        ]

        return torch.cat([numerical] + embeddings, dim=-1)

    @staticmethod
    def mean_aggregate(features, mask, dim):

        weights = mask.unsqueeze(-1).to(features.dtype)
        aggregated = (features * weights).sum(dim=dim)
        denominator = weights.sum(dim=dim).clamp(min=1.0)

        return aggregated / denominator

    def forward(
        self,
        target_num,
        target_cat,
        neighbour1_num,
        neighbour1_cat,
        neighbour2_num,
        neighbour2_cat,
        mask1,
        mask2
    ):

        x_target = self.encode_features(target_num, target_cat)
        x_neighbour1 = self.encode_features(
            neighbour1_num, neighbour1_cat
        )
        x_neighbour2 = self.encode_features(
            neighbour2_num, neighbour2_cat
        )

        aggregate_neighbour1 = self.mean_aggregate(
            x_neighbour1, mask1, dim=1
        )

        aggregate_neighbour2 = self.mean_aggregate(
            x_neighbour2, mask2, dim=2
        )

        h_target = F.relu(
            self.fc1(
                torch.cat(
                    [x_target, aggregate_neighbour1],
                    dim=-1
                )
            )
        )

        h_neighbour1 = F.relu(
            self.fc1(
                torch.cat(
                    [x_neighbour1, aggregate_neighbour2],
                    dim=-1
                )
            )
        )

        h_target = self.dropout(h_target)
        h_neighbour1 = self.dropout(h_neighbour1)

        aggregate_h_neighbour1 = self.mean_aggregate(
            h_neighbour1, mask1, dim=1
        )

        h_final = F.relu(
            self.fc2(
                torch.cat(
                    [h_target, aggregate_h_neighbour1],
                    dim=-1
                )
            )
        )

        h_final = self.dropout(h_final)

        return self.classifier(h_final).squeeze(-1)


# ------------------------------------------------------------
# Artifact loading
# ------------------------------------------------------------

REQUIRED_FILES = [
    MODEL_DIR / "full_lightgbm_v1.joblib",
    MODEL_DIR / "full_graphsage_v1.pt",
    MODEL_DIR / "X_test_full_recovered.joblib",
    GRAPH_DIR / "graph_numerical_features.npy",
    GRAPH_DIR / "graph_categorical_features.npy",
    GRAPH_DIR / "past_neighbor_matrix.npy",
    MODEL_DIR / "full_hybrid_config.json"
]

missing = [str(p) for p in REQUIRED_FILES if not p.exists()]

if missing:
    raise FileNotFoundError(
        "Missing RiskGraph artifacts:\n" + "\n".join(missing)
    )

# LightGBM
full_lgb_model = joblib.load(
    MODEL_DIR / "full_lightgbm_v1.joblib"
)

if not hasattr(full_lgb_model, "predict_proba"):
    raise TypeError(
        "Loaded LightGBM artifact does not expose predict_proba()."
    )

# Chronological test feature matrix
X_test_full = joblib.load(
    MODEL_DIR / "X_test_full_recovered.joblib"
)

if not isinstance(X_test_full, pd.DataFrame):
    X_test_full = pd.DataFrame(X_test_full)

assert X_test_full.shape == (88581, 459), (
    f"Unexpected test matrix shape: {X_test_full.shape}"
)

# Graph arrays: memory-mapped to limit RAM usage.
X_num_full = np.load(
    GRAPH_DIR / "graph_numerical_features.npy",
    mmap_mode="r"
)

X_cat_full = np.load(
    GRAPH_DIR / "graph_categorical_features.npy",
    mmap_mode="r"
)

neighbor_matrix = np.load(
    GRAPH_DIR / "past_neighbor_matrix.npy",
    mmap_mode="r"
)

assert X_num_full.shape == (TOTAL_NODES, 120)
assert X_cat_full.shape == (TOTAL_NODES, 49)
assert neighbor_matrix.shape == (TOTAL_NODES, 9)

# Hybrid configuration
with open(
    MODEL_DIR / "full_hybrid_config.json",
    "r",
    encoding="utf-8"
) as f:
    hybrid_config = json.load(f)

LGB_WEIGHT = float(hybrid_config["lightgbm_weight"])
GRAPH_WEIGHT = float(hybrid_config["graphsage_weight"])
HYBRID_THRESHOLD = float(hybrid_config["selected_threshold"])

assert np.isclose(LGB_WEIGHT + GRAPH_WEIGHT, 1.0)
assert np.isclose(LGB_WEIGHT, 0.95)
assert np.isclose(GRAPH_WEIGHT, 0.05)

# ------------------------------------------------------------
# GraphSAGE checkpoint restoration
# ------------------------------------------------------------

checkpoint = torch.load(
    MODEL_DIR / "full_graphsage_v1.pt",
    map_location=DEVICE,
    weights_only=False
)

state_dict = checkpoint.get(
    "model_state_dict",
    checkpoint.get("state_dict", checkpoint)
)

embedding_keys = sorted(
    [
        key for key in state_dict
        if key.startswith("embeddings.")
        and key.endswith(".weight")
    ],
    key=lambda x: int(x.split(".")[1])
)

assert len(embedding_keys) == 49

cat_cardinalities = [
    state_dict[key].shape[0]
    for key in embedding_keys
]

embedding_dim = state_dict[embedding_keys[0]].shape[1]
hidden_dim = state_dict["fc1.weight"].shape[0]
output_dim = state_dict["fc2.weight"].shape[0]

numerical_dim = (
    state_dict["fc1.weight"].shape[1] // 2
    - len(cat_cardinalities) * embedding_dim
)

assert numerical_dim == 120
assert embedding_dim == 4
assert hidden_dim == 128
assert output_dim == 64

model = TemporalGraphSAGE(
    numerical_dim=numerical_dim,
    categorical_cardinalities=cat_cardinalities,
    embedding_dim=embedding_dim,
    hidden_dim=hidden_dim,
    output_dim=output_dim,
    dropout=0.25
).to(DEVICE)

model.load_state_dict(state_dict, strict=True)
model.eval()


# ------------------------------------------------------------
# Exact two-hop temporal graph batch construction
# ------------------------------------------------------------

def prepare_graph_batch(batch_ids):

    batch_ids = np.asarray(batch_ids, dtype=np.int64)

    n1_raw = neighbor_matrix[batch_ids]

    mask1_np = n1_raw >= 0

    n1_safe = np.where(
        mask1_np,
        n1_raw,
        0
    ).astype(np.int64)

    n2_raw = neighbor_matrix[n1_safe]

    mask2_np = (
        (n2_raw >= 0)
        & mask1_np[:, :, None]
    )

    n2_safe = np.where(
        mask2_np,
        n2_raw,
        0
    ).astype(np.int64)

    target_num = torch.from_numpy(
        np.asarray(X_num_full[batch_ids], dtype=np.float32)
    )

    target_cat = torch.from_numpy(
        np.asarray(X_cat_full[batch_ids], dtype=np.int64)
    )

    neighbour1_num = torch.from_numpy(
        np.asarray(X_num_full[n1_safe], dtype=np.float32)
    )

    neighbour1_cat = torch.from_numpy(
        np.asarray(X_cat_full[n1_safe], dtype=np.int64)
    )

    neighbour2_num = torch.from_numpy(
        np.asarray(X_num_full[n2_safe], dtype=np.float32)
    )

    neighbour2_cat = torch.from_numpy(
        np.asarray(X_cat_full[n2_safe], dtype=np.int64)
    )

    mask1 = torch.from_numpy(mask1_np)
    mask2 = torch.from_numpy(mask2_np)

    return (
        target_num.to(DEVICE),
        target_cat.to(DEVICE),
        neighbour1_num.to(DEVICE),
        neighbour1_cat.to(DEVICE),
        neighbour2_num.to(DEVICE),
        neighbour2_cat.to(DEVICE),
        mask1.to(DEVICE),
        mask2.to(DEVICE)
    )


# ------------------------------------------------------------
# Unified RiskGraph inference
# ------------------------------------------------------------

def predict_riskgraph_nodes(node_ids):

    node_ids = np.asarray(node_ids, dtype=np.int64)

    if node_ids.ndim != 1 or len(node_ids) == 0:
        raise ValueError("Provide a non-empty 1D list of node IDs.")

    if len(np.unique(node_ids)) != len(node_ids):
        raise ValueError("Duplicate node IDs are not allowed.")

    if np.any(node_ids < TEST_START) or np.any(node_ids >= TEST_END):
        raise ValueError(
            f"Supported node range: {TEST_START} to {TEST_END - 1}."
        )

    test_positions = node_ids - TEST_START

    # LightGBM
    X_batch = X_test_full.iloc[test_positions]

    lgb_scores = full_lgb_model.predict_proba(
        X_batch
    )[:, 1]

    # Temporal GraphSAGE
    inputs = prepare_graph_batch(node_ids)

    with torch.no_grad():
        graph_logits = model(*inputs)
        graph_scores = torch.sigmoid(
            graph_logits
        ).cpu().numpy()

    # Hybrid ensemble
    hybrid_scores = (
        LGB_WEIGHT * lgb_scores
        + GRAPH_WEIGHT * graph_scores
    )

    results = []

    for index, node_id in enumerate(node_ids):

        hybrid_score = float(hybrid_scores[index])

        results.append({

            "node_id": int(node_id),

            "model_scores": {
                "lightgbm": float(lgb_scores[index]),
                "graphsage": float(graph_scores[index]),
                "hybrid": hybrid_score
            },

            "model_weights": {
                "lightgbm": LGB_WEIGHT,
                "graphsage": GRAPH_WEIGHT
            },

            "hybrid_threshold": HYBRID_THRESHOLD,

            "alert_status": (
                "above_threshold"
                if hybrid_score >= HYBRID_THRESHOLD
                else "below_threshold"
            ),

            "human_review_required": (
                hybrid_score >= HYBRID_THRESHOLD
            ),

            "fraud_confirmed": False,

            "prediction_timestamp_utc": (
                datetime.now(timezone.utc).isoformat()
            )
        })

    return results


def predict_riskgraph_node(node_id):
    return predict_riskgraph_nodes([node_id])[0]


def get_model_info():

    return {
        "project": "RiskGraph",
        "models": {
            "lightgbm": True,
            "temporal_graphsage": True,
            "hybrid": True
        },
        "model_weights": {
            "lightgbm": LGB_WEIGHT,
            "graphsage": GRAPH_WEIGHT
        },
        "threshold": HYBRID_THRESHOLD,
        "supported_node_range": [
            TEST_START,
            TEST_END - 1
        ],
        "input_mode": "Existing chronological test-node IDs",
        "human_review_required": True,
        "fraud_confirmation_enabled": False
    }
