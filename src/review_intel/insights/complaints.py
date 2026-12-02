import math
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from review_intel import catalog
from review_intel.config import PrioritySettings
from review_intel.insights.recommendations import MeasureAdvisor
from review_intel.schemas import ComplaintIssue, PriorityLevel, ReviewAnalysis, Sentiment
from review_intel.utils import clamp, compile_terms

GENERAL_ASPECT = "general"


@dataclass(frozen=True, slots=True)
class Grievance:
    review_id: str
    evidence: str
    intensity: float
    verified: bool
    critical_terms: tuple[str, ...]


class ComplaintPrioritizer:
    def __init__(
        self,
        settings: PrioritySettings | None = None,
        advisor: MeasureAdvisor | None = None,
        critical_terms: Sequence[str] = catalog.CRITICAL_TERMS,
    ) -> None:
        self._settings = settings or PrioritySettings()
        self._advisor = advisor or MeasureAdvisor()
        self._critical_pattern = compile_terms(critical_terms)

    def prioritize(self, analyses: Sequence[ReviewAnalysis]) -> list[ComplaintIssue]:
        groups = self._collect(analyses)
        if not groups:
            return []
        complaining_reviews = len({g.review_id for items in groups.values() for g in items})
        largest_group = max(len(items) for items in groups.values())
        issues = [
            self._build_issue(product_id, aspect, items, complaining_reviews, largest_group)
            for (product_id, aspect), items in groups.items()
        ]
        return sorted(
            issues, key=lambda issue: (issue.severity_score, issue.grievance_count), reverse=True
        )

    def _collect(
        self, analyses: Sequence[ReviewAnalysis]
    ) -> dict[tuple[str, str], list[Grievance]]:
        groups: dict[tuple[str, str], list[Grievance]] = defaultdict(list)
        for analysis in analyses:
            verified = self._is_verified(analysis)
            negatives = analysis.aspects_with(Sentiment.NEGATIVE)
            if negatives:
                for aspect in negatives:
                    grievance = self._grievance(
                        analysis.review_id, aspect.evidence, aspect.polarity, verified
                    )
                    groups[(analysis.product_id, aspect.aspect)].append(grievance)
            elif analysis.sentiment.label == Sentiment.NEGATIVE:
                grievance = self._grievance(
                    analysis.review_id, analysis.content, analysis.sentiment.polarity, verified
                )
                groups[(analysis.product_id, GENERAL_ASPECT)].append(grievance)
        return groups

    def _grievance(
        self, review_id: str, evidence: str, polarity: float, verified: bool
    ) -> Grievance:
        return Grievance(
            review_id=review_id,
            evidence=evidence,
            intensity=clamp(abs(polarity)),
            verified=verified,
            critical_terms=self._critical_terms_in(evidence),
        )

    def _critical_terms_in(self, text: str) -> tuple[str, ...]:
        if self._critical_pattern is None or not text:
            return ()
        return tuple(sorted({match.lower() for match in self._critical_pattern.findall(text)}))

    def _is_verified(self, analysis: ReviewAnalysis) -> bool:
        threshold = self._settings.visual_defect_threshold
        visual_proof = (
            analysis.visual is not None and analysis.visual.defect_probability >= threshold
        )
        consistency = analysis.consistency
        voice_proof = consistency.text_audio is not None and consistency.consistent
        return visual_proof or voice_proof

    def _build_issue(
        self,
        product_id: str,
        aspect: str,
        grievances: Sequence[Grievance],
        complaining_reviews: int,
        largest_group: int,
    ) -> ComplaintIssue:
        settings = self._settings
        count = len(grievances)
        relative = math.log1p(count) / math.log1p(largest_group)
        share = count / complaining_reviews
        frequency = 0.5 * relative + 0.5 * share
        intensity = float(np.mean([g.intensity for g in grievances]))
        terms = sorted({term for g in grievances for term in g.critical_terms})
        critical_share = sum(1 for g in grievances if g.critical_terms) / count
        critical = 0.5 + 0.5 * critical_share if terms else 0.0
        verified = sum(1 for g in grievances if g.verified)
        severity = clamp(
            settings.frequency_weight * frequency
            + settings.intensity_weight * intensity
            + settings.critical_weight * critical
            + settings.verification_weight * (verified / count)
        )
        priority = self._priority(severity, has_critical_terms=bool(terms))
        return ComplaintIssue(
            product_id=product_id,
            aspect=aspect,
            grievance_count=count,
            severity_score=round(severity, 4),
            priority=priority,
            intensity=round(intensity, 4),
            verified_count=verified,
            critical_terms=terms,
            sample_complaints=list(dict.fromkeys(g.evidence for g in grievances))[
                : settings.max_samples
            ],
            recommended_measures=self._advisor.recommend(aspect, priority, critical=bool(terms)),
            review_ids=list(dict.fromkeys(g.review_id for g in grievances)),
        )

    def _priority(self, severity: float, has_critical_terms: bool) -> PriorityLevel:
        settings = self._settings
        if severity >= settings.critical_threshold:
            return PriorityLevel.CRITICAL
        if severity >= settings.high_threshold or has_critical_terms:
            return PriorityLevel.HIGH
        if severity >= settings.medium_threshold:
            return PriorityLevel.MEDIUM
        return PriorityLevel.LOW
