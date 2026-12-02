from collections.abc import Mapping, Sequence

from review_intel import catalog
from review_intel.schemas import PriorityLevel


class MeasureAdvisor:
    def __init__(
        self,
        measures: Mapping[str, Sequence[str]] | None = None,
        escalations: Mapping[str, str] = catalog.ESCALATION_MEASURES,
        safety_aspect: str = "safety",
        fallback_aspect: str = "general",
    ) -> None:
        source = measures if measures is not None else catalog.CORRECTIVE_MEASURES
        self._measures = {aspect: tuple(actions) for aspect, actions in source.items()}
        self._escalations = dict(escalations)
        self._safety_aspect = safety_aspect
        self._fallback_aspect = fallback_aspect

    def recommend(self, aspect: str, priority: PriorityLevel, critical: bool = False) -> list[str]:
        actions: list[str] = []
        escalation = self._escalations.get(priority.value)
        if escalation:
            actions.append(escalation)
        actions.extend(
            self._measures.get(aspect) or self._measures.get(self._fallback_aspect, ())
        )
        if critical:
            actions.extend(self._measures.get(self._safety_aspect, ()))
        return list(dict.fromkeys(actions))
