"""
Champion / Challenger A/B Router
Routes scoring requests between champion and challenger models based on hash-based deterministic splitting.
"""

import hashlib
import logging
from typing import Dict, Literal
from dataclasses import dataclass, field
from datetime import datetime

logger = logging.getLogger(__name__)

ModelRole = Literal["champion", "challenger"]


@dataclass
class ABStats:
    """Rolling performance stats for A/B tracking."""
    model_role: ModelRole
    n_predictions: int = 0
    n_defaults: int = 0
    total_score: float = 0.0
    started_at: str = field(default_factory=lambda: datetime.utcnow().isoformat())

    @property
    def avg_score(self) -> float:
        return self.total_score / max(self.n_predictions, 1)

    @property
    def predicted_default_rate(self) -> float:
        return self.n_defaults / max(self.n_predictions, 1)


class ABRouter:
    """
    Deterministic traffic splitter for champion/challenger testing.

    Uses hash of application_id to ensure same application always
    goes to the same model (no contamination).

    Traffic split: 90% champion, 10% challenger (configurable).
    """

    def __init__(self, champion_weight: float = 0.90):
        assert 0 < champion_weight < 1
        self.champion_weight = champion_weight
        self.challenger_weight = 1 - champion_weight
        self.stats: Dict[ModelRole, ABStats] = {
            "champion": ABStats("champion"),
            "challenger": ABStats("challenger"),
        }
        logger.info(
            f"A/B router: {champion_weight:.0%} champion / {self.challenger_weight:.0%} challenger"
        )

    def route(self, application_id: str) -> ModelRole:
        """
        Deterministically route an application to champion or challenger.

        Args:
            application_id: Unique identifier (loan ID, customer ID, etc.)

        Returns:
            "champion" or "challenger"
        """
        hash_val = int(hashlib.md5(str(application_id).encode()).hexdigest(), 16)
        bucket = (hash_val % 100) / 100.0  # 0.0 – 0.99

        return "champion" if bucket < self.champion_weight else "challenger"

    def record_prediction(
        self, role: ModelRole, score: float, threshold: float = 0.5
    ):
        """Track a prediction for monitoring."""
        stats = self.stats[role]
        stats.n_predictions += 1
        stats.total_score += score
        if score >= threshold:
            stats.n_defaults += 1

    def should_promote_challenger(
        self,
        min_samples: int = 1000,
        improvement_threshold: float = 0.005,
    ) -> bool:
        """
        Decide whether challenger is ready to replace champion.

        Promotion criteria:
        - Challenger has ≥ min_samples predictions
        - Challenger predicted default rate is lower by ≥ improvement_threshold
          (in practice, use labeled outcomes for proper AUC comparison)
        """
        champ = self.stats["champion"]
        chal = self.stats["challenger"]

        if chal.n_predictions < min_samples:
            return False

        # Simplified: in production compare validated AUC on labeled data
        rate_improvement = champ.predicted_default_rate - chal.predicted_default_rate
        return rate_improvement >= improvement_threshold

    def get_summary(self) -> dict:
        """Return A/B test summary for monitoring dashboards."""
        return {
            role: {
                "n_predictions": s.n_predictions,
                "avg_score": round(s.avg_score, 4),
                "predicted_default_rate": round(s.predicted_default_rate, 4),
                "traffic_share": f"{self.champion_weight if role == 'champion' else self.challenger_weight:.0%}",
            }
            for role, s in self.stats.items()
        }
