import os

import pandas as pd

from src import config
from src.utils.logger import get_logger

logger = get_logger(__name__)
from src.metrics import mapk


def run_popularity_baseline():
    """Calculates a popularity baseline and returns the MAP@12 score."""
    logger.info("--- Running Popularity Baseline ---")

    logger.info("Loading full training data to determine global popularity...")
    transactions_df = pd.read_parquet(config.TRANSACTIONS_PARQUET)

    # Prevent Data Leakage
    transactions_df["t_dat"] = pd.to_datetime(transactions_df["t_dat"])
    max_date = transactions_df["t_dat"].max()
    split_date = max_date - pd.DateOffset(days=config.VALIDATION_DAYS - 1)

    logger.info(
        f"Splitting data at {split_date}. Using only data before this date for popularity."
    )

    train_df = transactions_df[transactions_df["t_dat"] < split_date]

    top_12_popular_items = (
        train_df.article_id.value_counts().nlargest(12).index.tolist()
    )
    # Ensure item IDs are strings, as they are in the evaluation set
    top_12_popular_items = [str(item) for item in top_12_popular_items]

    logger.info("--- Evaluating Baseline on the Validation Set ---")
    val_df_path = f"{config.PROCESSED_DATA_DIR}/validation.parquet"

    if not os.path.exists(val_df_path):
        logger.warning(
            f"Skipping baseline evaluation: Validation data not found at {val_df_path}."
        )
        return None

    val_df = pd.read_parquet(val_df_path)
    # Ensure article_id in validation is also string type for correct comparison
    val_df["article_id"] = val_df["article_id"].astype(str)

    actual_purchases = val_df.groupby("customer_id")["article_id"].apply(list)
    val_users = actual_purchases.index.tolist()

    # Predictions are the same for all users
    predicted = [top_12_popular_items] * len(val_users)
    actual = [actual_purchases[user_id] for user_id in val_users]

    map_at_12 = mapk(actual, predicted, k=12)
    logger.info(f"Baseline MAP@12: {map_at_12}")

    logger.info("--- Popularity Baseline Finished ---")
    return map_at_12
