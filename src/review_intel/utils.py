import re
from collections.abc import Iterable

import numpy as np


def clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, float(value)))


def ramp(value: float, low: float, high: float) -> float:
    if high <= low:
        return 1.0 if value >= high else 0.0
    return clamp((value - low) / (high - low))


def cosine_similarity(first: np.ndarray, second: np.ndarray) -> float:
    norm = float(np.linalg.norm(first) * np.linalg.norm(second))
    if norm == 0.0:
        return 0.0
    return float(np.dot(first, second) / norm)


def normalize_rows(matrix: np.ndarray) -> np.ndarray:
    matrix = np.asarray(matrix, dtype=np.float32)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return matrix / norms


def compile_terms(terms: Iterable[str]) -> re.Pattern[str] | None:
    unique_terms = {term.strip() for term in terms if term and term.strip()}
    cleaned = sorted(unique_terms, key=len, reverse=True)
    if not cleaned:
        return None
    alternatives = "|".join(re.escape(term) for term in cleaned)
    return re.compile(rf"\b(?:{alternatives})\b", re.IGNORECASE)
