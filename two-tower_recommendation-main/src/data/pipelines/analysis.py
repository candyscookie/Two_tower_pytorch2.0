from pathlib import Path

import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
import shap
import torch

from src import config
from src.models.two_tower import TwoTowerModel
from src.utils.logger import get_logger

logger = get_logger(__name__)


def run_shap_analysis(model_path=None):
    """
    Performs SHAP analysis on a trained model.

    Args:
        model_path (str, optional): Path to the saved model. Defaults to config.MODELS_DIR / "two_tower_model".
    """
    logger.info("--- Running SHAP Analysis ---")

    if model_path is None:
        model_path = f"{config.MODELS_DIR}/two_tower_model"

    if not Path(model_path).exists():
        logger.info(f"Model not found at {model_path}. Skipping SHAP analysis.")
        return

    logger.info("Loading validation data for SHAP analysis...")
    processed_dir = config.PROCESSED_DATA_DIR
    val_df_path = f"{processed_dir}/validation.parquet"

    try:
        val_df = pd.read_parquet(val_df_path)
        articles_df = pd.read_parquet(config.ARTICLES_PARQUET)
    except FileNotFoundError as e:
        logger.error(f"Error loading data: {e}")
        return

    logger.info(f"Loading model from {model_path}...")
    try:
        loaded_model = TwoTowerModel.load(model_path)
        loaded_model.eval()
        user_tower = loaded_model.user_tower
        item_tower = loaded_model.item_tower
    except (FileNotFoundError, RuntimeError, ValueError, KeyError) as error:
        logger.error("Error loading model for SHAP: %s", error)
        return

    # --- Prepare Data and Prediction Function for SHAP ---
    # Use a small sample for background (to estimate expected value) and explanation
    background_data_sample = val_df.sample(n=50, random_state=42, replace=True)
    explain_data_sample = val_df.sample(n=10, random_state=1, replace=True)

    user_features_list = [
        "age_scaled",
        "num_previous_purchases",
        "time_since_last_purchase",
        "avg_price_last_5_purchases",
        "fashion_news_frequency",
        "club_member_status",
        "sales_channel_id",
        "category_affinity",
        "tenure_scaled",
        "purchase_cycle_scaled",
        "basket_size_scaled",
        "price_sensitivity_scaled",
        "month_sin_scaled",
        "month_cos_scaled",
    ]

    # Select a representative item for explanation (e.g., the most popular item)
    # Explains the user-item score by fixing the item and varying user features.
    representative_item_id = articles_df["article_id"].iloc[0]
    rep_item_features_df = articles_df[
        articles_df["article_id"] == representative_item_id
    ]

    # Prepare item features for the item tower
    # Note: Assumes the item tower expects these keys. Adjust if ItemModel changed.
    rep_item_features = {
        feature: rep_item_features_df[feature].astype(str).tolist()
        for feature in (
            "article_id",
            "product_type_name",
            "colour_group_name",
            "perceived_colour_value_name",
            "graphical_appearance_name",
            "department_name",
            "index_group_name",
            "section_name",
        )
    }

    rep_item_features["image_features"] = torch.zeros((1, 2048), dtype=torch.float32)
    with torch.no_grad():
        rep_item_embedding = item_tower(rep_item_features)

    def predict_scores_for_user_features(user_features_df_input):
        """
        Prediction function for SHAP.
        Args:
            user_features_df_input: DataFrame or numpy array with user features.
        Returns:
            Numpy array of scores (dot product between user and item embedding).
        """
        # If input is numpy array (SHAP often passes this), convert to DataFrame
        if isinstance(user_features_df_input, np.ndarray):
            user_features_df_input = pd.DataFrame(
                user_features_df_input, columns=user_features_list
            )

        # Construct dictionary for User Tower
        user_features = {}

        # Numerical features
        for feature in [
            "age_scaled",
            "num_previous_purchases",
            "time_since_last_purchase",
            "avg_price_last_5_purchases",
            "tenure_scaled",
            "purchase_cycle_scaled",
            "basket_size_scaled",
            "price_sensitivity_scaled",
            "month_sin_scaled",
            "month_cos_scaled",
        ]:
            user_features[feature] = torch.as_tensor(
                user_features_df_input[feature].values.astype(np.float32)
            )

        # Categorical features
        for feature in [
            "fashion_news_frequency",
            "club_member_status",
            "sales_channel_id",
            "category_affinity",
            "customer_id",
        ]:
            if feature in user_features_df_input.columns:
                user_features[feature] = user_features_df_input[feature].astype(str).tolist()
            elif feature == "customer_id":
                user_features[feature] = ["0"] * len(user_features_df_input)

        with torch.no_grad():
            user_embeddings = user_tower(user_features)
            scores = user_embeddings @ rep_item_embedding.transpose(0, 1)
        return scores.cpu().numpy().flatten()

    explainer_features = background_data_sample[user_features_list].copy()
    explain_features = explain_data_sample[user_features_list].copy()

    logger.info("Creating SHAP explainer...")
    # Ensure types are correct for SHAP
    for col in [
        "fashion_news_frequency",
        "club_member_status",
        "sales_channel_id",
        "category_affinity",
    ]:
        if col in explainer_features.columns:
            explainer_features[col] = explainer_features[col].astype(str)
            explain_features[col] = explain_features[col].astype(str)

    # KernelExplainer is generic and works with any function
    explainer = shap.KernelExplainer(
        predict_scores_for_user_features, explainer_features
    )

    logger.info("Computing SHAP values (this may take a while)...")
    # nsamples controls the number of times to re-evaluate the model per explanation
    shap_values = explainer.shap_values(explain_features, nsamples=100)

    logger.info("Generating SHAP summary plot...")
    plt.figure()
    shap.summary_plot(shap_values, explain_features, show=False, plot_type="bar")
    plt.title(f"SHAP Feature Importance (User-Item Score)")
    plt.tight_layout()

    plot_path = f"{config.PROCESSED_DATA_DIR}/shap_summary.png"
    plt.savefig(plot_path)
    plt.close()

    # Log to MLflow if active run exists
    if mlflow.active_run():
        mlflow.log_artifact(plot_path, artifact_path="shap_analysis")
        logger.info(f"Logged SHAP plot to MLflow.")
    else:
        logger.info(f"Saved SHAP plot to {plot_path}.")

    logger.info("--- SHAP Analysis Finished ---")
