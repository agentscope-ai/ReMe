"""Uniform metric result contract for M1–M5."""

from dataclasses import dataclass, field


@dataclass
class MetricResult:
    """score in [0,1] (None = not scored); passed only meaningful for the M1 gate."""

    metric: str
    score: float | None
    passed: bool | None = None
    sub_scores: dict = field(default_factory=dict)
    details: dict = field(default_factory=dict)
    reasons: list = field(default_factory=list)

    def to_dict(self):
        """To dict."""
        return {
            "metric": self.metric,
            "score": self.score,
            "passed": self.passed,
            "sub_scores": self.sub_scores,
            "details": self.details,
            "reasons": self.reasons,
        }
