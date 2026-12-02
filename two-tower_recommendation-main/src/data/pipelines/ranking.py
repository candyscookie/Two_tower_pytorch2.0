"""
Pipeline for the Ranking Stage using CatBoost.
"""

from pathlib import Path

import mlflow
import mlflow.catboost
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from sklearn.model_selection import train_test_split

from src import config
from src.utils.logger import get_logger

logger = get_logger(__name__)


def load_feature_tables():
    """Loads auxiliary tables for feature engineering."""
    logger.info("Loading feature tables (Customers, Articles, Validation)...")
    customers = pd.read_parquet(f"{config.DATA_DIR}/customers.parquet")
    articles = pd.read_parquet(f"{config.DATA_DIR}/articles.parquet")
    validation = pd.read_parquet(f"{config.PROCESSED_DATA_DIR}/validation.parquet")
    return customers, articles, validation


def load_ranking_data():
    """
    Loads candidates and ground truth for ranking.
    """
    logger.info("Loading data for ranking...")

    candidates_df = pd.read_parquet(f"{config.PROCESSED_DATA_DIR}/candidates.parquet")
    val_df = pd.read_parquet(f"{config.PROCESSED_DATA_DIR}/validation.parquet")

    # Create a set of positive pairs (customer_id, article_id)
    # Validation data might contain multiple purchases of same item.
    # Ensure IDs are strings
    val_df["customer_id"] = val_df["customer_id"].astype(str)
    val_df["article_id"] = val_df["article_id"].astype(str)

    # Add a 'purchased' column to val_df (always 1)
    val_df["target"] = 1

    # Existence match
    positives = val_df[["customer_id", "article_id", "target"]].drop_duplicates()

    logger.info("Labeling candidates...")
    candidates_df["customer_id"] = candidates_df["customer_id"].astype(str)
    candidates_df["article_id"] = candidates_df["article_id"].astype(str)

    merged_df = candidates_df.merge(
        positives, on=["customer_id", "article_id"], how="left"
    )
    # Fill NaN targets with 0 (Not Purchased)
    merged_df["target"] = merged_df["target"].fillna(0).astype(int)

    logger.info(
        f"Class Balance: {merged_df['target'].value_counts(normalize=True).to_dict()}"
    )

    return merged_df


def feature_engineering(ranking_df, customers_df, articles_df, val_df):
    """
    Enriches the ranking dataset with User and Item features.
    Reuses engineered features from Two-Tower preprocessing.
    """
    logger.info("Enriching with features...")

    # Ensure IDs match
    customers_df["customer_id"] = customers_df["customer_id"].astype(str)
    articles_df["article_id"] = articles_df["article_id"].astype(str)
    val_df["customer_id"] = val_df["customer_id"].astype(str)

    # Extract Two-Tower engineered features (one row per user)
    tt_user_features = val_df.drop_duplicates(subset=["customer_id"])[
        [
            "customer_id",
            "tenure_scaled",
            "purchase_cycle_scaled",
            "basket_size_scaled",
            "price_sensitivity_scaled",
            "num_previous_purchases",
            "avg_price_last_5_purchases",
            "category_affinity",
        ]
    ].copy()

    # Merge Two-Tower features
    ranking_df = ranking_df.merge(tt_user_features, on="customer_id", how="left")

    # Merge basic User Features
    user_cols = [
        "customer_id",
        "FN",
        "Active",
        "club_member_status",
        "fashion_news_frequency",
        "age",
    ]
    customers_df["FN"] = customers_df["FN"].fillna(0)
    customers_df["Active"] = customers_df["Active"].fillna(0)
    customers_df["age"] = customers_df["age"].fillna(customers_df["age"].mean())
    customers_df["fashion_news_frequency"] = customers_df[
        "fashion_news_frequency"
    ].fillna("None")
    customers_df["club_member_status"] = customers_df["club_member_status"].fillna(
        "Unknown"
    )

    ranking_df = ranking_df.merge(customers_df[user_cols], on="customer_id", how="left")

    # Merge Item Features
    item_cols = [
        "article_id",
        "product_type_name",
        "product_group_name",
        "graphical_appearance_name",
        "colour_group_name",
        "perceived_colour_value_name",
        "department_name",
        "index_group_name",
        "section_name",
        "garment_group_name",
    ]
    ranking_df = ranking_df.merge(articles_df[item_cols], on="article_id", how="left")

    # Fill NaN for numeric features
    numeric_features = [
        "tenure_scaled",
        "purchase_cycle_scaled",
        "basket_size_scaled",
        "price_sensitivity_scaled",
        "num_previous_purchases",
        "avg_price_last_5_purchases",
    ]
    for col in numeric_features:
        if col in ranking_df.columns:
            ranking_df[col] = ranking_df[col].fillna(0)

    # Convert Categoricals to Strings (CatBoost requirement)
    cat_features = [
        "club_member_status",
        "fashion_news_frequency",
        "category_affinity",
        "product_type_name",
        "product_group_name",
        "graphical_appearance_name",
        "colour_group_name",
        "perceived_colour_value_name",
        "department_name",
        "index_group_name",
        "section_name",
        "garment_group_name",
    ]

    for col in cat_features:
        if col in ranking_df.columns:
            ranking_df[col] = ranking_df[col].astype(str).fillna("Unknown")

    return ranking_df, cat_features


# Define feature list globally to ensure consistency between Train and Predict
RANKER_NUMERIC_FEATURES = [
    "age",
    "FN",
    "Active",
    "retrieval_rank",
    "retrieval_score",
    "tenure_scaled",
    "purchase_cycle_scaled",
    "basket_size_scaled",
    "price_sensitivity_scaled",
    "num_previous_purchases",
    "avg_price_last_5_purchases",
]


def get_feature_names(cat_features):
    return RANKER_NUMERIC_FEATURES + cat_features


def train_ranker(hyperparams: dict = None):
    """
    Trains the CatBoost Ranker.
    """
    logger.info("--- Training Ranker ---")

    # 1. Load Data
    # 1. Load Data
    ranking_df = load_ranking_data()
    customers, articles, val = load_feature_tables()

    ranking_df, cat_features = feature_engineering(ranking_df, customers, articles, val)

    features = get_feature_names(cat_features)
    X = ranking_df[features]
    y = ranking_df["target"]

    if hyperparams is None:
        # Load from config or best_params.json
        params_path = config.MODELS_DIR / "ranker_best_params.json"
        if params_path.exists():
            logger.info(f"Loading best params from {params_path}")
            hyperparams = pd.read_json(params_path, typ="series").to_dict()
        else:
            logger.info("Using default Ranker hyperparameters.")
            hyperparams = {
                "iterations": config.RANKER_ITERATIONS,
                "learning_rate": config.RANKER_LEARNING_RATE,
                "depth": config.RANKER_DEPTH,
                "l2_leaf_reg": 3.0,
                "subsample": 0.8,
            }

    # Enable GPU if available (auto-add)
    if "task_type" not in hyperparams:
        hyperparams["task_type"] = "GPU"
        hyperparams["devices"] = "0"

    logger.info(f"Training CatBoost Ranker with params: {hyperparams}")

    model = CatBoostClassifier(
        **hyperparams, cat_features=cat_features, eval_metric="AUC", verbose=100
    )

    model.fit(X, y)

    model_path = config.MODELS_DIR / "catboost_ranker.cbm"
    model.save_model(str(model_path))
    logger.info(f"Ranker model saved to {model_path}")

    if mlflow.active_run():
        mlflow.catboost.log_model(model, "ranker_model")


def predict_ranker(candidates_df, model=None, preloaded_data=None):
    """
    Re-ranks candidates using the saved (or passed) model.
    preloaded_data: dict with 'customers_df', 'articles_df', 'val_df'
    """
    if model is None:
        model_path = config.MODELS_DIR / "catboost_ranker.cbm"
        if not model_path.exists():
            raise FileNotFoundError("Ranker model not found.")

        model = CatBoostClassifier()
        model.load_model(str(model_path))

    # Unpack or Load preloaded data
    if preloaded_data:
        customers_df = preloaded_data.get("customers_df")
        articles_df = preloaded_data.get("articles_df")
        val_df = preloaded_data.get("val_df")
    else:
        # Load if not provided
        customers_df, articles_df, val_df = load_feature_tables()

    # Feature Engineering (Must be same as train)
    ranking_df, cat_features = feature_engineering(
        candidates_df, customers_df, articles_df, val_df
    )

    features = get_feature_names(cat_features)

    # Predict Probabilities
    scores = model.predict_proba(ranking_df[features])[:, 1]

    return scores


def run_ranking_evaluation(previous_map: float = None):
    """
    Evaluates the trained ranker on the validation set.

    Args:
        previous_map: Optional MAP score from previous stage (Two-Tower) for lift calculation.
    """
    logger.info("--- Running Ranker Evaluation ---")

    # 1. Load Data
    candidates_path = f"{config.PROCESSED_DATA_DIR}/candidates.parquet"
    candidates_df = pd.read_parquet(candidates_path)

    # 2. Predict Scores
    logger.info("Scoring candidates with Ranker...")
    candidates_df["ranker_score"] = predict_ranker(candidates_df)

    # Sort by User and Score (desc)
    candidates_df = candidates_df.sort_values(
        by=["customer_id", "ranker_score"], ascending=[True, False]
    )

    logger.info(f"Selecting Top-{config.TOP_K} per user...")
    top_k_recs = candidates_df.groupby("customer_id").head(config.TOP_K)

    # Predicted: List of article_ids (strings)
    predicted_df = (
        top_k_recs.groupby("customer_id")["article_id"].apply(list).reset_index()
    )
    # Ensure strings
    predicted_df["article_id"] = predicted_df["article_id"].apply(
        lambda x: [str(i) for i in x]
    )

    # Ground Truth: Load Validation
    val_path = f"{config.PROCESSED_DATA_DIR}/validation.parquet"
    val_df = pd.read_parquet(val_path)
    actual_df = val_df.groupby("customer_id")["article_id"].apply(list).reset_index()
    actual_df["article_id"] = actual_df["article_id"].apply(
        lambda x: [str(i) for i in x]
    )

    # Align Users
    # Evaluate users present in both
    eval_df = predicted_df.merge(
        actual_df, on="customer_id", how="inner", suffixes=("_pred", "_actual")
    )

    predicted = eval_df["article_id_pred"].tolist()
    actual = eval_df["article_id_actual"].tolist()

    from src.metrics import compute_all_metrics

    logger.info("Computing metrics...")
    metrics = compute_all_metrics(actual, predicted, k=12)

    # 7. Log Results
    from src.pipelines.evaluation import log_step_metrics

    if mlflow.active_run():
        log_step_metrics(
            stage_name="2-Stage", metrics=metrics, previous_map=previous_map
        )

    return metrics


if __name__ == "__main__":
    train_ranker()
    run_ranking_evaluation()
