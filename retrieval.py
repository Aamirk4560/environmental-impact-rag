"""Semantic search over the environmental impact assessment dataset."""

from functools import lru_cache
from pathlib import Path

import faiss
import numpy as np
import pandas as pd

DATA_FILE = Path(__file__).parent / "data" / "environmental_impact_assessment_dataset.csv"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


@lru_cache(maxsize=1)
def load_encoder():
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(EMBEDDING_MODEL)


def embed(texts: list[str]) -> np.ndarray:
    vectors = load_encoder().encode(texts, normalize_embeddings=True)
    return np.asarray(vectors, dtype=np.float32)


def describe(row: pd.Series) -> str:
    return (
        f"{row['Project Type']} project. "
        f"Land use: {row['Land Use (sq km)']} sq km. "
        f"Emissions: {row['Emissions (tons/year)']} tons/year. "
        f"Water requirement: {row['Water Requirement (liters/day)']} liters/day. "
        f"Mitigation measures: {row['Mitigation Measures']}. "
        f"Legal compliance: {row['Legal Compliance']}."
    )


@lru_cache(maxsize=1)
def load_index() -> tuple[faiss.Index, list[str]]:
    documents = pd.read_csv(DATA_FILE).apply(describe, axis=1).tolist()
    vectors = embed(documents)
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    return index, documents


def search(query: str, count: int = 5) -> list[str]:
    index, documents = load_index()
    _, matches = index.search(embed([query]), min(count, len(documents)))
    return [documents[i] for i in matches[0]]
