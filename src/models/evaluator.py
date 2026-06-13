"""
Credit Risk Model Evaluation — Gini, KS, Scorecard Metrics
"""

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve
import logging

logger = logging.getLogger(__name__)


def gini_coefficient(y_true, y_score) -> float:
    """Gini = 2 * AUC - 1 (standard credit risk metric)."""
    return 2 * roc_auc_score(y_true, y_score) - 1


def ks_statistic(y_true, y_score) -> float:
    """Kolmogorov-Smirnov statistic — max separation between default/non-default score distributions."""
    fpr, tpr, _ = roc_curve(y_true, y_score)
    return float(np.max(tpr - fpr))


class CreditRiskEvaluator:
    def evaluate(self, model, X: pd.DataFrame, y: pd.Series, name: str = "model") -> dict:
        probs = model.predict_proba(X)[:, 1]
        auc = roc_auc_score(y, probs)
        gini = gini_coefficient(y, probs)
        ks = ks_statistic(y, probs)

        metrics = {
            "roc_auc": round(auc, 4),
            "gini": round(gini, 4),
            "ks_statistic": round(ks, 4),
        }
        logger.info(f"[{name}] AUC={auc:.4f} | Gini={gini:.4f} | KS={ks:.4f}")
        return metrics

    def print_comparison(self, champ: dict, chal: dict):
        print("\n" + "=" * 50)
        print(f"{'Metric':<20} {'Champion':>12} {'Challenger':>12} {'Delta':>10}")
        print("=" * 50)
        for k in champ:
            delta = chal[k] - champ[k]
            winner = "⬆ CHAL" if delta > 0 else "  "
            print(f"{k:<20} {champ[k]:>12.4f} {chal[k]:>12.4f} {delta:>+9.4f} {winner}")
        print("=" * 50)
