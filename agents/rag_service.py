import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity


class RAGKnowledgeBase:
    """
    Loads the saved RiskGraph knowledge chunks and document vectors.

    Query embeddings use the same SentenceTransformer family as the
    original retrieval pipeline.
    """

    def __init__(
        self,
        artifact_dir=None,
        model_name=None
    ):
        self.artifact_dir = Path(
            artifact_dir or os.getenv(
                "RISKGRAPH_RAG_DIR",
                "artifacts/rag"
            )
        )

        chunks_path = (
            self.artifact_dir /
            "riskgraph_knowledge_chunks.json"
        )

        vectors_path = (
            self.artifact_dir /
            "riskgraph_document_vectors.npy"
        )

        if not chunks_path.exists():
            raise FileNotFoundError(chunks_path)

        if not vectors_path.exists():
            raise FileNotFoundError(vectors_path)

        with open(chunks_path, encoding="utf-8") as handle:
            self.chunks = json.load(handle)

        self.document_vectors = np.load(
            vectors_path,
            mmap_mode="r"
        )

        if len(self.chunks) != self.document_vectors.shape[0]:
            raise ValueError(
                "RAG chunk/vector alignment failed."
            )

        if self.document_vectors.ndim != 2:
            raise ValueError(
                "Document vectors must be a 2D matrix."
            )

        self.model_name = (
            model_name
            or os.getenv(
                "RISKGRAPH_EMBEDDING_MODEL",
                "sentence-transformers/all-MiniLM-L6-v2"
            )
        )

        self.embedding_model = None

    def _load_embedding_model(self):
        if self.embedding_model is None:
            from sentence_transformers import SentenceTransformer

            self.embedding_model = SentenceTransformer(
                self.model_name
            )

        return self.embedding_model

    def retrieve(self, query, top_k=4):

        if not isinstance(query, str) or not query.strip():
            raise ValueError(
                "Query must be a non-empty string."
            )

        top_k = min(
            max(1, int(top_k)),
            len(self.chunks)
        )

        model = self._load_embedding_model()

        query_vector = model.encode(
            [query],
            convert_to_numpy=True,
            normalize_embeddings=True
        ).astype(np.float32)

        if query_vector.shape[1] != self.document_vectors.shape[1]:
            raise ValueError(
                "Query/document embedding dimensions differ."
            )

        scores = cosine_similarity(
            query_vector,
            self.document_vectors
        )[0]

        ranked_indices = np.argsort(scores)[::-1][:top_k]

        results = []

        for index in ranked_indices:

            chunk = self.chunks[int(index)]

            results.append({
                "chunk_id": chunk["chunk_id"],
                "document_id": chunk["document_id"],
                "title": chunk["title"],
                "category": chunk["category"],
                "source_type": chunk["source_type"],
                "similarity_score": float(scores[index]),
                "text": chunk["text"]
            })

        return pd.DataFrame(results)
