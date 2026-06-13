"""
Credit Risk MLOps — Full Training Pipeline Orchestrator

Runs: data load → feature engineering → train → evaluate → register → A/B setup

Usage:
    python src/pipeline/run_pipeline.py --config configs/default.yaml
"""

import argparse
import logging
from pathlib import Path

import mlflow
import yaml

from src.features.feature_engineering import CreditRiskFeatureEngineer
from src.models.trainer import CreditRiskTrainer
from src.models.evaluator import CreditRiskEvaluator
from src.models.registry import ModelRegistry
from src.pipeline.data_loader import HomeCreditDataLoader

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def run_pipeline(config: dict):
    mlflow.set_tracking_uri(config.get("mlflow_uri", "mlruns"))
    mlflow.set_experiment(config.get("experiment_name", "credit-risk"))

    with mlflow.start_run(run_name=f"pipeline-{config['version']}") as run:
        logger.info(f"MLflow run: {run.info.run_id}")
        mlflow.log_params(config.get("model_params", {}))

        # 1. Load data
        logger.info("Loading data...")
        loader = HomeCreditDataLoader(data_dir=config["data_dir"])
        df_train, df_val = loader.load(val_size=config.get("val_size", 0.2))
        logger.info(f"Train: {len(df_train):,} | Val: {len(df_val):,}")

        # 2. Feature engineering
        logger.info("Engineering features...")
        engineer = CreditRiskFeatureEngineer()
        X_train, y_train, feature_names = engineer.fit_transform(df_train)
        X_val, y_val, _ = engineer.transform(df_val)
        logger.info(f"Features: {len(feature_names)}")

        # 3. Train
        logger.info("Training models...")
        trainer = CreditRiskTrainer(config.get("model_params", {}))
        champion, challenger = trainer.train_champion_challenger(
            X_train, y_train, X_val, y_val
        )

        # 4. Evaluate
        logger.info("Evaluating...")
        evaluator = CreditRiskEvaluator()
        champ_metrics = evaluator.evaluate(champion, X_val, y_val, name="champion")
        chal_metrics = evaluator.evaluate(challenger, X_val, y_val, name="challenger")

        for k, v in champ_metrics.items():
            mlflow.log_metric(f"champion_{k}", v)
        for k, v in chal_metrics.items():
            mlflow.log_metric(f"challenger_{k}", v)

        evaluator.print_comparison(champ_metrics, chal_metrics)

        # 5. Register models
        logger.info("Registering models...")
        registry = ModelRegistry()
        registry.register(
            model=champion,
            name="credit-risk-champion",
            metrics=champ_metrics,
            feature_names=feature_names,
            run_id=run.info.run_id,
        )
        registry.register(
            model=challenger,
            name="credit-risk-challenger",
            metrics=chal_metrics,
            feature_names=feature_names,
            run_id=run.info.run_id,
        )

        logger.info("Pipeline complete.")
        logger.info(f"Champion ROC-AUC: {champ_metrics['roc_auc']:.4f}")
        return champ_metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    run_pipeline(config)


if __name__ == "__main__":
    main()
