"""
Hyperparameter tuning for the CatBoost ranker using Optuna.
"""

from pathlib import Path

import mlflow
import optuna
import pandas as pd
from catboost import CatBoostClassifier
from optuna.integration import CatBoostPruningCallback
from sklearn.model_selection import train_test_split

from src import config
from src.pipelines.ranking import (
    feature_engineering,
    get_feature_names,
    load_feature_tables,
    load_ranking_data,
)
from src.utils.logger import get_logger

logger = get_logger(__name__)


def create_objective(X_train, y_train, X_val, y_val, cat_features, task_type="CPU"):
    """
    Creates the Optuna objective function for CatBoost tuning.
    """

    def objective(trial):
        # Focus on 3 essential parameters for faster tuning
        params = {
            "iterations": trial.suggest_int("iterations", 50, 300),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
            "depth": trial.suggest_int("depth", 4, 8),
        }

        model = CatBoostClassifier(
            **params,
            cat_features=cat_features,
            eval_metric="AUC",
            early_stopping_rounds=config.RANKER_EARLY_STOPPING,
            verbose=0,
            allow_writing_files=False,
            task_type=task_type,
            devices="0" if task_type == "GPU" else None,
        )

        model.fit(
            X_train,
            y_train,
            eval_set=(X_val, y_val),
            # callbacks=[CatBoostPruningCallback(trial, "AUC")], # Not supported on GPU
        )

        return model.get_best_score()["validation"]["AUC"]

    return objective


def tune_ranker(n_trials: int = None) -> dict:
    """
    Runs hyperparameter tuning for the CatBoost ranker.

    Args:
        n_trials: Number of Optuna trials. Defaults to config.RANKER_TUNING_TRIALS.

    Returns:
        Best hyperparameters found.
    """
    if n_trials is None:
        n_trials = config.RANKER_TUNING_TRIALS

    logger.info(f"--- Starting Ranker Hyperparameter Tuning ({n_trials} trials) ---")

    # Load and prepare data
    ranking_df = load_ranking_data()
    customers, articles, val = load_feature_tables()
    ranking_df, cat_features = feature_engineering(ranking_df, customers, articles, val)

    # Subsampling for faster tuning (20% of data)
    logger.info("Subsampling data (20%) for faster tuning...")
    # Use train_test_split for stratified sampling
    ranking_df, _, y, _ = train_test_split(
        ranking_df,
        ranking_df["target"],
        train_size=0.2,
        random_state=42,
        stratify=ranking_df["target"],
    )

    # Features to use (includes Two-Tower engineered features)
    features = get_feature_names(cat_features)

    X = ranking_df[features]
    y = ranking_df["target"]

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    logger.info(f"Tuning Train size: {len(X_train)}, Tuning Val size: {len(X_val)}")

    # Create study
    study = optuna.create_study(
        direction="maximize",
        study_name="catboost_ranker_tuning",
        pruner=optuna.pruners.MedianPruner(n_warmup_steps=10),
    )

    # Optuna-MLflow callback
    mlflow_callback = optuna.integration.MLflowCallback(
        tracking_uri=mlflow.get_tracking_uri(),
        metric_name="AUC",
        create_experiment=False,
        mlflow_kwargs={"nested": True},
    )

    # Run optimization
    # Pass 'task_type="GPU"' to objective via partial if needed, or hardcode in objective
    study.optimize(
        create_objective(X_train, y_train, X_val, y_val, cat_features, task_type="GPU"),
        n_trials=n_trials,
        callbacks=[mlflow_callback],
        show_progress_bar=True,
    )

    logger.info(f"Best trial AUC: {study.best_value:.4f}")
    logger.info(f"Best params: {study.best_params}")

    # Save best params
    best_params_path = config.MODELS_DIR / "ranker_best_params.json"
    pd.Series(study.best_params).to_json(best_params_path)
    logger.info(f"Saved best params to {best_params_path}")

    if mlflow.active_run():
        mlflow.log_params({f"best_{k}": v for k, v in study.best_params.items()})
        mlflow.log_metric("best_auc", study.best_value)
        mlflow.log_artifact(str(best_params_path))

    return study.best_params


if __name__ == "__main__":
    tune_ranker()
