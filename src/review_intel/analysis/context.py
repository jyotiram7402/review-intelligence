from dataclasses import dataclass, field

import numpy as np

from review_intel.schemas import ConsistencyReport


@dataclass(slots=True)
class AuthenticityContext:
    text: str
    product_id: str = "general"
    reviewer_id: str | None = None
    rating: float | None = None
    polarity: float = 0.0
    embedding: np.ndarray | None = None
    consistency: ConsistencyReport = field(default_factory=ConsistencyReport)
    fused_vector: np.ndarray | None = None
