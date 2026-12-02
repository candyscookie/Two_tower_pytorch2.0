"""Generate ranking candidates with the trained PyTorch Two-Tower model."""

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


def generate_candidates(k=100):
    """Generate top-k candidates for each validation user and save them to Parquet."""
    logger.info("--- Generating %s Candidates per User ---", k)
    model_path = config.MODELS_DIR / "two_tower_model"
    val_path = config.PROCESSED_DATA_DIR / "validation.parquet"
    output_path = config.PROCESSED_DATA_DIR / "candidates.parquet"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    try:
        model = TwoTowerModel.load(model_path, map_location=device).to(device)
    except (FileNotFoundError, RuntimeError, ValueError, KeyError) as error:
        logger.error("Failed to load model: %s", error)
        return

    val_df = pd.read_parquet(val_path)
    users_df = val_df.drop_duplicates(subset=["customer_id"]).copy()
    categorical_features = list(USER_CATEGORICAL_FEATURES)
    numeric_features = list(USER_NUMERIC_FEATURES)
    user_features = users_df[categorical_features + numeric_features].copy()
    user_features[categorical_features] = user_features[categorical_features].astype(str)
    user_features[numeric_features] = user_features[numeric_features].astype(np.float32)

    batch_size = 1000
    data_loader = DataLoader(
        user_features.to_dict("records"),
        batch_size=batch_size,
        collate_fn=collate_features,
        num_workers=0,
    )
    customer_ids = users_df["customer_id"].astype(str).to_numpy()
    candidates = []

    with torch.no_grad():
        for batch_index, batch in enumerate(
            tqdm(
                data_loader,
                total=math.ceil(len(users_df) / batch_size),
                desc="Generating candidates",
                unit="batch",
            )
        ):
            scores, item_ids = model(batch, k=k)
            scores = scores.cpu().numpy()
            start = batch_index * batch_size
            for offset, customer_id in enumerate(
                customer_ids[start : start + len(item_ids)]
            ):
                candidates.append(
                    pd.DataFrame(
                        {
                            "customer_id": customer_id,
                            "article_id": item_ids[offset],
                            "retrieval_score": scores[offset],
                            "retrieval_rank": range(1, len(item_ids[offset]) + 1),
                        }
                    )
                )

    if not candidates:
        raise ValueError("No validation users were available for candidate generation")
    candidates_df = pd.concat(candidates, ignore_index=True)
    logger.info("Saving %s candidates to %s", len(candidates_df), output_path)
    candidates_df.to_parquet(output_path, index=False)
    logger.info("Candidate generation complete.")


if __name__ == "__main__":
    generate_candidates(k=config.TOP_K * 10)
