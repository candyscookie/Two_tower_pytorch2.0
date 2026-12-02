import math

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from src import config
from src.data.torch_dataset import collate_features
from src.models.two_tower import (
    USER_CATEGORICAL_FEATURES,
    USER_NUMERIC_FEATURES,
    TwoTowerModel,
)
from src.utils.logger import get_logger

logger = get_logger(__name__)
from src.metrics import compute_all_metrics, mapk
from src.pipelines.evaluation import log_step_metrics


def evaluate_model(stage_name: str = "Model", previous_map: float = None):
    """
    Evaluates a trained model and returns metrics dict.

    Args:
        stage_name: Name for logging (e.g., "Two-Tower", "2-Stage").
        previous_map: Previous stage MAP@12 for lift calculation.

    Returns:
        Dict with all metrics, or None if model not found.
    """
    logger.info(f"--- Running {stage_name} Evaluation ---")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Evaluating on %s.", device)
    model_path = config.MODELS_DIR / "two_tower_model"

    try:
        logger.info(f"Loading model from: {model_path}")
        model = TwoTowerModel.load(model_path, map_location=device).to(device)
    except (FileNotFoundError, RuntimeError, ValueError, KeyError) as error:
        logger.error("Could not load model: %s", error)
        return None

    processed_dir = config.PROCESSED_DATA_DIR
    val_df_path = f"{processed_dir}/validation.parquet"
    val_df = pd.read_parquet(val_df_path)
    val_users = val_df.customer_id.unique()
    val_users_df = val_df[val_df.customer_id.isin(val_users)].drop_duplicates(
        subset=["customer_id"]
    )

    logger.info(f"Generating predictions for {len(val_users)} users...")

    batch_size = 1024
    categorical_features = list(USER_CATEGORICAL_FEATURES)
    numeric_features = list(USER_NUMERIC_FEATURES)
    user_records = val_users_df[categorical_features + numeric_features].copy()
    user_records[categorical_features] = user_records[categorical_features].astype(str)
    user_records[numeric_features] = user_records[numeric_features].astype(np.float32)
    val_loader = DataLoader(
        user_records.to_dict("records"),
        batch_size=batch_size,
        collate_fn=collate_features,
        num_workers=0,
    )
    all_predictions = []
    num_batches = math.ceil(len(val_users) / batch_size)

    for batch_features in tqdm(
        val_loader, total=num_batches, desc=f"Evaluating {stage_name}", unit="batch"
    ):
        with torch.no_grad():
            _, top_items = model(batch_features, k=12)
        all_predictions.extend(top_items)
    predicted = all_predictions

    actual_purchases = val_df.groupby("customer_id")["article_id"].apply(list)
    actual = [actual_purchases.get(cid, []) for cid in val_users_df["customer_id"]]
    actual = [[str(item) for item in purchase_list] for purchase_list in actual]

    # Compute all metrics
    metrics = compute_all_metrics(actual, predicted, k=12)

    # Log with per-step formatting
    log_step_metrics(stage_name, metrics, previous_map)

    logger.info(f"--- {stage_name} Evaluation Finished ---")

    return metrics


from catboost import CatBoostClassifier

from src.pipelines.ranking import get_feature_names, predict_ranker


def generate_submission_file():
    """
    Generates the submission file for the Kaggle competition using the 2-Stage System.
    1. Retrieval: Generate Top-100 candidates using Two-Tower (inference).
    2. Ranking: Score candidates using CatBoost Ranker.
    3. Selection: Select Top-12 items.
    """
    logger.info("--- Generating Submission File (2-Stage) ---")

    # --- 1. Load Models & Data ---

    # Two-Tower Model
    model_path = config.MODELS_DIR / "two_tower_model"
    try:
        logger.info(f"Loading Two-Tower model from: {model_path}")
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        tt_model = TwoTowerModel.load(model_path, map_location=device).to(device)
    except (FileNotFoundError, RuntimeError, ValueError, KeyError) as error:
        logger.error("Could not load Two-Tower model: %s", error)
        return

    # Ranker Model
    ranker_path = config.MODELS_DIR / "catboost_ranker.cbm"

    logger.info(f"Loading Ranker model from: {ranker_path}")
    ranker_model = CatBoostClassifier()
    ranker_model.load_model(str(ranker_path))

    # Feature Tables (Pre-load for optimization)
    logger.info("Loading feature tables...")
    customers_df = pd.read_parquet(config.CUSTOMERS_PARQUET)
    train_df = pd.read_parquet(f"{config.PROCESSED_DATA_DIR}/train.parquet")
    articles_df = pd.read_parquet(f"{config.DATA_DIR}/articles.parquet")

    # Validation data is used as a proxy for engineered features (tenure, purchase_cycle, etc)
    # Features must be available for all users in submission.
    # 'feature_engineering' currently merges from 'val_df'.
    # Missing users receive NaN features.
    # TODO: Create 'user_features.parquet' for all users to handle Cold Start properly.
    val_df = pd.read_parquet(f"{config.PROCESSED_DATA_DIR}/validation.parquet")

    preloaded_data = {
        "customers_df": customers_df,
        "articles_df": articles_df,
        "val_df": val_df,
    }

    # Submission Targets: Union of Sample Submission and Transactions (Kaggle Rule)
    # "All customers who made purchases... must be scored" + "All found in sample submission"

    # 1. Sample Submission Users
    submission_df = pd.read_parquet(f"{config.DATA_DIR}/sample_submission.parquet")
    sample_sub_users = submission_df.customer_id.unique()

    # 2. Transaction Users (Training Data)
    transactions_df = pd.read_parquet(config.TRANSACTIONS_PARQUET)
    train_users = transactions_df.customer_id.unique()

    # 3. Union
    submission_customers = np.unique(np.concatenate([sample_sub_users, train_users]))

    logger.info(f"Unique customers (Sample Sub): {len(sample_sub_users)}")
    logger.info(f"Unique customers (Train): {len(train_users)}")
    logger.info(
        f"Total unique customers for submission (Union): {len(submission_customers)}"
    )

    # Filter customers_df for target users
    submission_customers_df = customers_df[
        customers_df.customer_id.isin(submission_customers)
    ].copy()

    # 2. Add Two-Tower Features (Latest snapshot)
    latest_user_features = train_df.sort_values("t_dat").groupby("customer_id").tail(1)

    relevant_cols = [
        "customer_id",
        "age_scaled",
        "fashion_news_frequency",
        "club_member_status",
        "sales_channel_id",
        "num_previous_purchases",
        "time_since_last_purchase",
        "avg_price_last_5_purchases",
        "category_affinity",
        "tenure_scaled",
        "purchase_cycle_scaled",
        "basket_size_scaled",
        "price_sensitivity_scaled",
        "month_sin_scaled",
        "month_cos_scaled",
    ]

    # Merge latest dynamic features
    # Static features (FN, Active, age, etc) are already in submission_customers_df from customers_df
    # Only DYNAMIC features are needed from train_df
    dynamic_cols = [
        "num_previous_purchases",
        "time_since_last_purchase",
        "avg_price_last_5_purchases",
        "tenure_scaled",
        "purchase_cycle_scaled",
        "basket_size_scaled",
        "price_sensitivity_scaled",
        "month_sin_scaled",
        "month_cos_scaled",
        "category_affinity",
        "age_scaled",
        "sales_channel_id",
    ]

    cols_to_select = ["customer_id"] + [
        c for c in dynamic_cols if c in latest_user_features.columns
    ]
    latest_user_features = latest_user_features[cols_to_select]

    submission_customers_df = submission_customers_df.merge(
        latest_user_features, on="customer_id", how="left"
    )

    # Fill constraints for Two-Tower input
    if "age_scaled" in submission_customers_df.columns:
        submission_customers_df["age_scaled"] = submission_customers_df[
            "age_scaled"
        ].fillna(0)

    submission_customers_df.fillna(
        {
            "num_previous_purchases": 0,
            "time_since_last_purchase": 0,
            "avg_price_last_5_purchases": train_df["price"].mean(),
            "fashion_news_frequency": "Unknown",
            "club_member_status": "Unknown",
            "sales_channel_id": "Unknown",
            "category_affinity": "Unknown",
            "tenure_scaled": 0,
            "purchase_cycle_scaled": 0,
            "basket_size_scaled": 0,
            "price_sensitivity_scaled": 0,
            "month_sin_scaled": 0,
            "month_cos_scaled": 0,
        },
        inplace=True,
    )

    # --- 2. Batch Processing ---

    logger.info(f"Generating predictions for {len(submission_customers)} users...")

    batch_size = 1000  # Smaller batch for safety with ranking overhead
    all_predictions = []

    # Prepare Tensor features once (vectors)
    # Optimization: Convert DF columns to numpy arrays once
    user_feats_np = {
        col: submission_customers_df[col].astype(str).values
        if col
        in [
            "customer_id",
            "fashion_news_frequency",
            "club_member_status",
            "sales_channel_id",
            "category_affinity",
        ]
        else submission_customers_df[col].astype(np.float32).values
        for col in relevant_cols
    }

    customer_ids = user_feats_np["customer_id"]

    num_batches = math.ceil(len(submission_customers) / batch_size)

    for i in tqdm(range(num_batches), desc="Generating Submission", unit="batch"):
        start = i * batch_size
        end = start + batch_size

        # 2a. Two-Tower Inference
        batch_inputs = {
            key: value[start:end].tolist() for key, value in user_feats_np.items()
        }
        current_batch_ids = customer_ids[start:end]

        with torch.no_grad():
            top_k_scores, top_k_ids = tt_model(batch_inputs, k=config.TOP_K)
        top_k_scores = top_k_scores.cpu().numpy()

        # 2b. Prepare Candidates for Ranking
        batch_candidates_list = []
        for j, cid in enumerate(current_batch_ids):
            items = top_k_ids[j]
            scores = top_k_scores[j]

            batch_candidates = pd.DataFrame(
                {
                    "customer_id": cid,  # cid is already str from input DF
                    "article_id": items,
                    "retrieval_score": scores,
                    "retrieval_rank": range(1, len(items) + 1),
                }
            )
            batch_candidates_list.append(batch_candidates)

        if not batch_candidates_list:
            continue

        mini_candidates_df = pd.concat(batch_candidates_list, ignore_index=True)

        # 2c. Ranker Inference
        # Optimized: Pass pre-loaded data
        ranker_scores = predict_ranker(
            mini_candidates_df, model=ranker_model, preloaded_data=preloaded_data
        )

        mini_candidates_df["ranker_score"] = ranker_scores

        # 2d. Sort & Select Top-12
        mini_candidates_df = mini_candidates_df.sort_values(
            by=["customer_id", "ranker_score"], ascending=[True, False]
        )

        top_12 = mini_candidates_df.groupby("customer_id").head(12)

        # 2e. Format
        preds = top_12.groupby("customer_id")["article_id"].apply(lambda x: " ".join(x))
        all_predictions.append(preds)

    # --- 3. Finalize ---
    if all_predictions:
        final_preds_series = pd.concat(all_predictions)
        submission_df = submission_df.set_index("customer_id")
        submission_df["prediction"] = final_preds_series
        submission_df = submission_df.reset_index()
        # Fill missing with default (coverage expected if iterating all users)
        submission_df["prediction"] = submission_df["prediction"].fillna("")

    submission_path = f"{config.PROCESSED_DATA_DIR}/submission.csv"
    logger.info(f"Saving submission file to {submission_path}...")
    submission_df.to_csv(submission_path, index=False)
    logger.info("Submission file generated successfully.\n")
