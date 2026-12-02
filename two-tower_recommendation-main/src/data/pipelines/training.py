from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from src import config
from src.data.torch_dataset import (
    CandidateItemDataset,
    collate_features,
    create_dataloader,
    load_image_feature_map,
)
from src.models.two_tower import ITEM_CATEGORICAL_FEATURES, TwoTowerModel
from src.utils.logger import get_logger

logger = get_logger(__name__)


def _candidate_features(item_ids, image_feature_map):
    articles_df = pd.read_parquet(config.ARTICLES_PARQUET)
    articles_df["article_id"] = articles_df["article_id"].astype(str)
    item_features = list(ITEM_CATEGORICAL_FEATURES)[1:]
    candidates_df = pd.DataFrame({"article_id": item_ids})
    candidates_df = candidates_df.merge(
        articles_df[["article_id"] + item_features], on="article_id", how="left"
    )
    candidates_df[item_features] = candidates_df[item_features].fillna("Unknown")
    candidates_df["image_features"] = candidates_df["article_id"].map(
        image_feature_map
    )
    candidates_df["image_features"] = candidates_df["image_features"].apply(
        lambda value: value if isinstance(value, np.ndarray) else np.zeros(2048, np.float32)
    )
    return candidates_df


def _mean_loss(model, data_loader, description):
    model.eval()
    total_loss = 0.0
    batch_count = 0
    with torch.no_grad():
        for batch in tqdm(data_loader, desc=description, unit="batch", leave=False):
            loss = model.compute_loss(batch)
            total_loss += loss.item()
            batch_count += 1
    if batch_count == 0:
        raise ValueError(f"No records were found for {description}")
    return total_loss / batch_count


def _train_epochs(
    model, train_loader, val_loader, epochs, learning_rate, checkpoint_path, stage
):
    optimizer = torch.optim.Adagrad(model.parameters(), lr=learning_rate)
    best_val_loss = float("inf")

    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        batch_count = 0
        progress = tqdm(train_loader, desc=f"{stage} {epoch + 1}/{epochs}", unit="batch")
        for batch in progress:
            optimizer.zero_grad()
            loss = model.compute_loss(batch)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            batch_count += 1
            progress.set_postfix(loss=f"{loss.item():.4f}")

        if batch_count == 0:
            raise ValueError(f"No records were found for {stage} training")
        train_loss = total_loss / batch_count
        val_loss = _mean_loss(
            model, val_loader, f"{stage} validation {epoch + 1}/{epochs}"
        )
        logger.info(
            "%s epoch %d/%d - loss: %.4f - val_loss: %.4f",
            stage,
            epoch + 1,
            epochs,
            train_loss,
            val_loss,
        )
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            model.save(checkpoint_path)


def _encode_candidates(model, candidate_loader, candidate_ids):
    model.eval()
    embeddings = []
    with torch.no_grad():
        for batch in tqdm(candidate_loader, desc="Indexing candidates", unit="batch"):
            embeddings.append(model.item_tower(batch).cpu())
    if not embeddings:
        raise ValueError("No candidate items were available to index")
    model.set_candidates(torch.cat(embeddings, dim=0), candidate_ids)


def train_model(only_save=False):
    """Train the retrieval model or rebuild its saved candidate index."""
    processed_dir = Path(config.PROCESSED_DATA_DIR)
    checkpoint_path = Path(config.CHECKPOINT_DIR) / "best_weights.pt"
    model_path = Path(config.MODELS_DIR) / "two_tower_model"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Using %s for two-tower training.", device)

    item_ids = np.load(processed_dir / "item_ids.npy", allow_pickle=True).astype(str)
    image_feature_map = load_image_feature_map(config.IMAGE_FEATURES_PATH)
    model = TwoTowerModel(config.EMBEDDING_DIM).to(device)

    if checkpoint_path.exists():
        logger.info("Loading checkpoint from %s", checkpoint_path)
        try:
            model = TwoTowerModel.load(checkpoint_path, map_location=device).to(device)
        except (RuntimeError, ValueError, KeyError) as error:
            if only_save:
                raise RuntimeError(
                    f"Could not load the checkpoint required for recovery: {error}"
                ) from error
            logger.warning("Checkpoint could not be loaded; training from scratch: %s", error)
    elif only_save:
        raise FileNotFoundError(
            f"Cannot rebuild the model without a checkpoint: {checkpoint_path}"
        )

    candidate_features = _candidate_features(item_ids, image_feature_map)
    candidate_loader = DataLoader(
        CandidateItemDataset(candidate_features),
        batch_size=config.BATCH_SIZE,
        collate_fn=collate_features,
        num_workers=0,
    )

    if not only_save:
        train_loader = create_dataloader(
            processed_dir / "train.parquet",
            image_feature_map,
            config.BATCH_SIZE,
            shuffle=True,
        )
        val_loader = create_dataloader(
            processed_dir / "validation.parquet",
            image_feature_map,
            config.BATCH_SIZE,
        )
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

        _train_epochs(
            model,
            train_loader,
            val_loader,
            config.EPOCHS,
            config.LEARNING_RATE,
            checkpoint_path,
            "Training",
        )

        model = TwoTowerModel.load(checkpoint_path, map_location=device).to(device)
        fine_tune_loader = create_dataloader(
            config.FINE_TUNE_FILE,
            image_feature_map,
            config.BATCH_SIZE,
            shuffle=True,
        )
        _train_epochs(
            model,
            fine_tune_loader,
            val_loader,
            config.FINE_TUNE_EPOCHS,
            config.FINE_TUNE_LEARNING_RATE,
            checkpoint_path,
            "Fine-tuning",
        )
        model = TwoTowerModel.load(checkpoint_path, map_location=device).to(device)
    else:
        logger.info("Skipping training and rebuilding the candidate index.")

    _encode_candidates(model, candidate_loader, item_ids)
    model.save(model_path)
    logger.info("Saved PyTorch two-tower model to %s", model_path)
    return model
