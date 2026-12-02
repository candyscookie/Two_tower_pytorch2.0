from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from src import config
from src.utils.logger import get_logger

logger = get_logger(__name__)


def load_dataframes(data_dir: Path):
    logger.info("Loading articles and customers dataframes...")
    articles_df = pd.read_parquet(data_dir / "articles.parquet")
    customers_df = pd.read_parquet(data_dir / "customers.parquet")
    customers_df["age"] = customers_df["age"].astype("float32")
    return articles_df, customers_df


def _get_date_range(data_dir: Path) -> pd.Timestamp:
    """
    Reads only the date column from transactions to find the date range for filtering.
    """
    logger.info("Determining date range for filtering transactions...")
    t_dat_df = pd.read_parquet(
        data_dir / "transactions_train.parquet",
        columns=["t_dat"],
    )
    max_date = pd.to_datetime(t_dat_df["t_dat"].max())

    if config.TRAIN_DAYS is None:
        logger.info("Using full history for training (TRAIN_DAYS is None).")
        return None

    total_days = config.TRAIN_DAYS + config.VALIDATION_DAYS
    start_date = max_date - pd.DateOffset(days=total_days - 1)
    logger.info(f"Filtering transactions from {start_date.date()} to {max_date.date()}")
    return start_date


def load_filtered_transactions(
    data_dir: Path, start_date: pd.Timestamp
) -> pd.DataFrame:
    if start_date is not None:
        logger.info(f"Loading filtered transactions from {start_date.date()}...")
    else:
        logger.info("Loading filtered transactions from the beginning of time...")

    if start_date is None:
        logger.info("Loading full transactions dataset (no date filtering)...")
        transactions_df = pd.read_parquet(data_dir / "transactions_train.parquet")
    else:
        start_date_str = start_date.strftime("%Y-%m-%d")

        transactions_df = pd.read_parquet(
            data_dir / "transactions_train.parquet",
            filters=[("t_dat", ">=", start_date_str)],
        )
    transactions_df["price"] = transactions_df["price"].astype("float32")
    return transactions_df


def _add_user_history_features(
    df: pd.DataFrame, articles_df: pd.DataFrame
) -> pd.DataFrame:
    df = df.sort_values(by=["customer_id", "t_dat"]).reset_index(drop=True)
    grouped = df.groupby("customer_id")

    df["num_previous_purchases"] = grouped.cumcount()
    df["last_purchased_item_id"] = grouped["article_id"].shift(1).fillna(-1).astype(int)
    df["time_since_last_purchase"] = (
        df["t_dat"] - grouped["t_dat"].shift(1)
    ).dt.days.fillna(0)

    shifted_avg_multi_index = (
        grouped["price"]
        .rolling(window=5, min_periods=1)
        .mean()
        .groupby("customer_id")
        .shift(1)
    )

    shifted_avg_single_index = shifted_avg_multi_index.reset_index(level=0, drop=True)

    df["avg_price_last_5_purchases"] = shifted_avg_single_index

    df["avg_price_last_5_purchases"] = df["avg_price_last_5_purchases"].fillna(
        df["price"].mean()
    )

    # --- New Features Implementation ---

    # 1. Tenure (Days since first purchase)
    # Calculated dynamically for each transaction (at that point in time).
    # For User Tower static inference, the "current" tenure is required.
    # Calculates tenure *at the moment of transaction* for training.
    first_purchase_date = grouped["t_dat"].transform("min")
    df["tenure"] = (df["t_dat"] - first_purchase_date).dt.days

    # 2. Purchase Cycle (Avg days between purchases)
    # (max_date - min_date) / (count - 1)
    # This is a static feature per user (summary of history)
    user_max_date = grouped["t_dat"].transform("max")
    user_min_date = grouped["t_dat"].transform("min")
    user_count = grouped["t_dat"].transform("count")

    # Avoid division by zero for single purchase users
    purchase_cycle = (user_max_date - user_min_date).dt.days / (user_count - 1)
    df["purchase_cycle"] = purchase_cycle.fillna(0).replace([np.inf, -np.inf], 0)

    # 3. Basket Size (Avg items per transaction)
    # count / num_unique_dates
    num_unique_dates = grouped["t_dat"].transform("nunique")
    df["basket_size"] = user_count / num_unique_dates

    # --- Features requiring Category Info ---
    # Merge minimal article info
    df = df.merge(
        articles_df[["article_id", "section_name"]], on="article_id", how="left"
    )

    # 4. Relative Price Sensitivity
    # Ratio: Price paid / Global Avg Price for that category (section)
    # Calculate global avg price per section (using the full available history in df)
    section_avg_prices = df.groupby("section_name")["price"].transform("mean")
    df["relative_price"] = df["price"] / section_avg_prices

    # User's average relative price sensitivity
    # > 1.0 = Buys expensive items for that category
    # < 1.0 = Buys cheap items for that category
    # Regrouping required due to merge modification of df
    df["price_sensitivity"] = (
        df.groupby("customer_id")["relative_price"].transform("mean").fillna(1.0)
    )

    # 5. Time-Weighted Category Affinity
    # Weight = exp(-lambda * days_ago)
    # Lambda = 0.01 (approx 3 months half-life)
    max_date = df["t_dat"].max()
    days_ago = (max_date - df["t_dat"]).dt.days
    df["affinity_weight"] = np.exp(-0.01 * days_ago)

    # Sum weights per user+section
    affinity_scores = (
        df.groupby(["customer_id", "section_name"])["affinity_weight"]
        .sum()
        .reset_index()
    )

    # Find section with max score for each user
    # Sort by score desc, then drop duplicates keeping first (max)
    top_affinity = affinity_scores.sort_values(
        ["customer_id", "affinity_weight"], ascending=[True, False]
    )
    top_affinity = top_affinity.drop_duplicates("customer_id", keep="first")[
        ["customer_id", "section_name"]
    ]
    top_affinity = top_affinity.rename(columns={"section_name": "category_affinity"})

    # Merge affinity back to main df
    df = df.merge(top_affinity, on="customer_id", how="left")

    # Cleanup temporary columns
    df = df.drop(columns=["relative_price", "affinity_weight", "section_name"])

    return df


def create_features(
    transactions_df: pd.DataFrame, articles_df: pd.DataFrame, customers_df: pd.DataFrame
) -> pd.DataFrame:
    logger.info("Creating features...")

    # Optimize: Calculate history features BEFORE merging with large metadata tables
    # This significantly reduces memory usage during the sort operation in _add_user_history_features
    transactions_df["t_dat"] = pd.to_datetime(transactions_df["t_dat"])

    transactions_df = _add_user_history_features(transactions_df, articles_df)

    df = transactions_df.merge(articles_df, on="article_id", how="left")
    df = df.merge(customers_df, on="customer_id", how="left")

    df["day_of_week"] = df["t_dat"].dt.dayofweek
    df["month"] = df["t_dat"].dt.month
    df["year"] = df["t_dat"].dt.year

    # 6. Cyclical Time Features
    df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12)
    df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)

    return df


def fit_transformers(train_df: pd.DataFrame) -> tuple[dict, dict]:
    scalers = {}
    numerical_features = [
        "price",
        "age",
        "tenure",
        "purchase_cycle",
        "basket_size",
        "price_sensitivity",
        "month_sin",
        "month_cos",
    ]
    for feature in numerical_features:
        scaler = StandardScaler()
        train_df[f"{feature}_scaled"] = scaler.fit_transform(train_df[[feature]])
        scalers[feature] = scaler

    vocabularies = {}
    categorical_features = [
        "product_type_name",
        "graphical_appearance_name",
        "colour_group_name",
        "perceived_colour_value_name",
        "perceived_colour_master_name",
        "department_name",
        "index_name",
        "index_group_name",
        "section_name",
        "garment_group_name",
        "fashion_news_frequency",
        "club_member_status",
        "sales_channel_id",
        "category_affinity",
    ]
    for feature in categorical_features:
        train_df[feature] = train_df[feature].astype(str).fillna("Unknown")
        unique_values = train_df[feature].unique().tolist()
        if "Unknown" not in unique_values:
            unique_values.append("Unknown")
        vocabularies[feature] = np.array(unique_values)

    return scalers, vocabularies


def transform_data(df: pd.DataFrame, scalers: dict, vocabularies: dict) -> pd.DataFrame:
    logger.info("Applying transformers...")
    for feature, scaler in scalers.items():
        df[f"{feature}_scaled"] = scaler.transform(df[[feature]])

    for feature, vocab in vocabularies.items():
        df[feature] = df[feature].astype(str).fillna("Unknown")
        df[feature] = pd.Categorical(df[feature], categories=vocab).fillna("Unknown")

    return df


def generate_train_val_split(transactions_df: pd.DataFrame):
    """Generates a single train/validation split based on the latest data."""
    logger.info(
        f"Generating a single train/val split: {config.TRAIN_DAYS} training days, {config.VALIDATION_DAYS} validation days."
    )
    transactions_df["t_dat"] = pd.to_datetime(transactions_df["t_dat"])
    max_date = transactions_df["t_dat"].max()

    val_start_date = max_date - pd.DateOffset(days=config.VALIDATION_DAYS - 1)
    val_end_date = max_date

    train_end_date = val_start_date - pd.DateOffset(days=1)

    if config.TRAIN_DAYS is None:
        train_start_date = transactions_df["t_dat"].min()
        logger.info(
            f"Training start date determined from data: {train_start_date.date()}"
        )
    else:
        train_start_date = train_end_date - pd.DateOffset(days=config.TRAIN_DAYS - 1)

    logger.info(
        f"Training window: {train_start_date.date()} to {train_end_date.date()}"
    )
    logger.info(f"Validation window: {val_start_date.date()} to {val_end_date.date()}")

    train_df = transactions_df[
        (transactions_df["t_dat"] >= train_start_date)
        & (transactions_df["t_dat"] <= train_end_date)
    ]

    val_df = transactions_df[
        (transactions_df["t_dat"] >= val_start_date)
        & (transactions_df["t_dat"] <= val_end_date)
    ].copy()

    if train_df.empty or val_df.empty:
        raise ValueError(
            "Could not create train/val split. Check date ranges and data availability."
        )

    return train_df, val_df


def save_artifacts(
    train_df, val_df, fine_tune_df, scalers, vocabularies, user_ids, item_ids
):
    """Saves the processed data and artifacts."""
    processed_dir = config.PROCESSED_DATA_DIR
    processed_dir.mkdir(parents=True, exist_ok=True)

    logger.info(f"Saving processed data to {processed_dir}...")
    train_df.to_parquet(config.INTERACTIONS_FILE)
    val_df.to_parquet(config.VALIDATION_FILE)
    fine_tune_df.to_parquet(config.FINE_TUNE_FILE)

    np.save(f"{processed_dir}/user_ids.npy", user_ids)
    np.save(f"{processed_dir}/item_ids.npy", item_ids)

    for feature, scaler in scalers.items():
        joblib.dump(scaler, f"{processed_dir}/{feature}_scaler.joblib")

    for feature, vocab in vocabularies.items():
        np.save(f"{processed_dir}/{feature}_vocab.npy", vocab)


def run_preprocessing_pipeline():
    articles_df, customers_df = load_dataframes(config.DATA_DIR)

    # Determine date range and load only necessary part of transactions data
    start_date = _get_date_range(config.DATA_DIR)
    transactions_df = load_filtered_transactions(config.DATA_DIR, start_date)

    customers_df["age"] = customers_df["age"].fillna(customers_df["age"].mean())

    # --- Create features BEFORE splitting to preserve user history ---
    logger.info("Creating features on full dataset (Train + Validation)...")
    full_features_df = create_features(transactions_df, articles_df, customers_df)

    del transactions_df

    train_fold_df, val_fold_df = generate_train_val_split(full_features_df)

    del full_features_df

    scalers, vocabularies = fit_transformers(train_fold_df)

    user_ids = customers_df.customer_id.unique().astype(str)
    item_ids = articles_df.article_id.unique().astype(str)

    del customers_df, articles_df

    train_processed = transform_data(train_fold_df, scalers, vocabularies)
    val_processed = transform_data(val_fold_df, scalers, vocabularies)

    # --- Fine-Tuning Dataset Creation ---
    logger.info("Creating fine-tuning dataset (recent history)...")
    # Calculate start date for fine-tuning
    train_max_date = train_processed["t_dat"].max()
    fine_tune_start_date = train_max_date - pd.DateOffset(
        days=config.FINE_TUNE_DAYS - 1
    )

    fine_tune_processed = train_processed[
        train_processed["t_dat"] >= fine_tune_start_date
    ].copy()

    logger.info(
        f"Fine-tuning window: {fine_tune_start_date.date()} to {train_max_date.date()}"
    )
    logger.info(f"Fine-tuning dataset size: {len(fine_tune_processed)}")

    del train_fold_df, val_fold_df

    save_artifacts(
        train_processed,
        val_processed,
        fine_tune_processed,
        scalers,
        vocabularies,
        user_ids,
        item_ids,
    )

    logger.info("\nPreprocessing pipeline finished successfully.")
