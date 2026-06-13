"""
Champion / Challenger Training for Credit Risk Models
"""

import logging
import numpy as np
import pandas as pd
from typing import Tuple
import lightgbm as lgb
import xgboost as xgb
from sklearn.model_selection import StratifiedKFold

logger = logging.getLogger(__name__)

LGB_PARAMS = {
    "objective": "binary",
    "metric": "auc",
    "n_estimators": 1000,
    "learning_rate": 0.05,
    "num_leaves": 63,
    "max_depth": -1,
    "min_child_samples": 20,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "reg_alpha": 0.1,
    "reg_lambda": 1.0,
    "class_weight": "balanced",
    "random_state": 42,
    "n_jobs": -1,
    "verbose": -1,
}

XGB_PARAMS = {
    "objective": "binary:logistic",
    "eval_metric": "auc",
    "n_estimators": 800,
    "learning_rate": 0.05,
    "max_depth": 6,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "scale_pos_weight": 11,
    "random_state": 42,
    "tree_method": "hist",
    "n_jobs": -1,
}


class CreditRiskTrainer:
    def __init__(self, config: dict = None):
        self.config = config or {}

    def train_champion_challenger(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_val: pd.DataFrame,
        y_val: pd.Series,
    ) -> Tuple:
        """Train LightGBM (champion) and XGBoost (challenger)."""
        logger.info("Training LightGBM champion...")
        champion = lgb.LGBMClassifier(**LGB_PARAMS)
        champion.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(200)],
        )

        logger.info("Training XGBoost challenger...")
        challenger = xgb.XGBClassifier(**XGB_PARAMS)
        challenger.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            verbose=200,
        )

        return champion, challenger

    def cross_validate(self, model_class, params: dict, X: pd.DataFrame, y: pd.Series, n_folds: int = 5) -> dict:
        """Stratified K-fold cross-validation."""
        from sklearn.metrics import roc_auc_score
        skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=42)
        scores = []
        for fold, (train_idx, val_idx) in enumerate(skf.split(X, y)):
            model = model_class(**params)
            model.fit(X.iloc[train_idx], y.iloc[train_idx])
            preds = model.predict_proba(X.iloc[val_idx])[:, 1]
            auc = roc_auc_score(y.iloc[val_idx], preds)
            scores.append(auc)
            logger.info(f"  Fold {fold+1}: AUC={auc:.4f}")
        mean, std = np.mean(scores), np.std(scores)
        logger.info(f"CV AUC: {mean:.4f} ± {std:.4f}")
        return {"cv_auc_mean": mean, "cv_auc_std": std, "cv_scores": scores}
