from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from src import config

USER_CATEGORICAL_FEATURES = {
    "customer_id": "user_ids.npy",
    "fashion_news_frequency": "fashion_news_frequency_vocab.npy",
    "club_member_status": "club_member_status_vocab.npy",
    "sales_channel_id": "sales_channel_id_vocab.npy",
    "category_affinity": "category_affinity_vocab.npy",
}
ITEM_CATEGORICAL_FEATURES = {
    "article_id": "item_ids.npy",
    "product_type_name": "product_type_name_vocab.npy",
    "colour_group_name": "colour_group_name_vocab.npy",
    "perceived_colour_value_name": "perceived_colour_value_name_vocab.npy",
    "graphical_appearance_name": "graphical_appearance_name_vocab.npy",
    "department_name": "department_name_vocab.npy",
    "index_group_name": "index_group_name_vocab.npy",
    "section_name": "section_name_vocab.npy",
}
USER_NUMERIC_FEATURES = (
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
)
IMAGE_FEATURE_DIM = 2048


def _read_vocabulary(filename):
    vocab_path = Path(config.PROCESSED_DATA_DIR) / filename
    try:
        return [str(value) for value in np.load(vocab_path, allow_pickle=True)]
    except FileNotFoundError:
        return ["Unknown"]


def _load_vocabularies():
    return {
        "user": {
            feature: _read_vocabulary(filename)
            for feature, filename in USER_CATEGORICAL_FEATURES.items()
        },
        "item": {
            feature: _read_vocabulary(filename)
            for feature, filename in ITEM_CATEGORICAL_FEATURES.items()
        },
    }


def _as_text_list(values):
    if isinstance(values, torch.Tensor):
        values = values.detach().cpu().tolist()
    elif isinstance(values, np.ndarray):
        values = values.tolist()
    elif isinstance(values, (str, bytes)):
        values = [values]
    return [
        value.decode("utf-8") if isinstance(value, bytes) else str(value)
        for value in values
    ]


class CategoricalEmbedding(nn.Module):
    def __init__(self, vocabulary, embedding_dim):
        super().__init__()
        self.indices = {value: index + 1 for index, value in enumerate(vocabulary)}
        self.embedding = nn.Embedding(len(vocabulary) + 1, embedding_dim)

    def forward(self, values):
        indices = [self.indices.get(value, 0) for value in _as_text_list(values)]
        input_ids = torch.tensor(indices, dtype=torch.long, device=self.embedding.weight.device)
        return self.embedding(input_ids)


class UserModel(nn.Module):
    def __init__(self, embedding_dim, vocabularies=None):
        super().__init__()
        self.embedding_dim = embedding_dim
        vocabularies = vocabularies or _load_vocabularies()["user"]
        self.categorical_embeddings = nn.ModuleDict(
            {
                feature: CategoricalEmbedding(vocabularies[feature], embedding_dim)
                for feature in USER_CATEGORICAL_FEATURES
            }
        )
        self.numeric_layers = nn.ModuleDict(
            {feature: nn.Linear(1, embedding_dim) for feature in USER_NUMERIC_FEATURES}
        )
        input_dim = embedding_dim * (
            len(USER_CATEGORICAL_FEATURES) + len(USER_NUMERIC_FEATURES)
        )
        self.dense = nn.Linear(input_dim, embedding_dim)

    def forward(self, inputs):
        device = self.dense.weight.device
        embeddings = [
            self.categorical_embeddings[feature](inputs[feature])
            for feature in USER_CATEGORICAL_FEATURES
        ]
        for feature in USER_NUMERIC_FEATURES:
            values = torch.as_tensor(inputs[feature], dtype=torch.float32, device=device)
            embeddings.append(self.numeric_layers[feature](values.reshape(-1, 1)))
        return self.dense(torch.cat(embeddings, dim=1))


class ItemModel(nn.Module):
    def __init__(self, embedding_dim, vocabularies=None):
        super().__init__()
        self.embedding_dim = embedding_dim
        vocabularies = vocabularies or _load_vocabularies()["item"]
        self.categorical_embeddings = nn.ModuleDict(
            {
                feature: CategoricalEmbedding(vocabularies[feature], embedding_dim)
                for feature in ITEM_CATEGORICAL_FEATURES
            }
        )
        self.image_dense = nn.Linear(IMAGE_FEATURE_DIM, embedding_dim)
        input_dim = embedding_dim * (len(ITEM_CATEGORICAL_FEATURES) + 1)
        self.dense = nn.Linear(input_dim, embedding_dim)

    def forward(self, inputs):
        device = self.dense.weight.device
        embeddings = [
            self.categorical_embeddings[feature](inputs[feature])
            for feature in ITEM_CATEGORICAL_FEATURES
        ]
        image_features = torch.as_tensor(
            inputs["image_features"], dtype=torch.float32, device=device
        )
        if image_features.ndim == 1:
            image_features = image_features.unsqueeze(0)
        embeddings.append(self.image_dense(image_features))
        return self.dense(torch.cat(embeddings, dim=1))


class TwoTowerModel(nn.Module):
    def __init__(
        self,
        embedding_dim,
        candidate_embeddings=None,
        candidate_item_ids=None,
        vocabularies=None,
    ):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.vocabularies = vocabularies or _load_vocabularies()
        self.user_tower = UserModel(embedding_dim, self.vocabularies["user"])
        self.item_tower = ItemModel(embedding_dim, self.vocabularies["item"])
        self.register_buffer("candidate_embeddings", None)
        self.candidate_item_ids = []
        if candidate_embeddings is not None:
            self.set_candidates(candidate_embeddings, candidate_item_ids)

    def set_candidates(self, embeddings, item_ids):
        if item_ids is None:
            raise ValueError("candidate_item_ids must be provided with candidate embeddings")
        embeddings = torch.as_tensor(embeddings, dtype=torch.float32)
        item_ids = _as_text_list(item_ids)
        if embeddings.ndim != 2 or embeddings.shape[0] != len(item_ids):
            raise ValueError("Candidate embeddings and item IDs must have matching rows")
        if not item_ids:
            raise ValueError("At least one candidate item is required")
        self.candidate_embeddings = embeddings.to(next(self.parameters()).device)
        self.candidate_item_ids = item_ids

    def compute_loss(self, batch):
        user_features = {key: batch[key] for key in USER_CATEGORICAL_FEATURES}
        user_features.update({key: batch[key] for key in USER_NUMERIC_FEATURES})
        item_features = {
            key: batch[key]
            for key in list(ITEM_CATEGORICAL_FEATURES) + ["image_features"]
        }
        user_embeddings = self.user_tower(user_features)
        item_embeddings = self.item_tower(item_features)

        logits = user_embeddings @ item_embeddings.transpose(0, 1)
        logits = logits / config.TEMPERATURE
        article_id_embedding = self.item_tower.categorical_embeddings["article_id"]
        item_ids = torch.tensor(
            [
                article_id_embedding.indices.get(value, 0)
                for value in _as_text_list(batch["article_id"])
            ],
            dtype=torch.long,
            device=logits.device,
        )
        duplicate_items = item_ids[:, None].eq(item_ids[None, :])
        duplicate_items.fill_diagonal_(False)
        logits = logits.masked_fill(duplicate_items, torch.finfo(logits.dtype).min)
        labels = torch.arange(logits.shape[0], device=logits.device)
        return F.cross_entropy(logits, labels)

    def forward(self, user_features, k=None):
        if self.candidate_embeddings is None:
            raise RuntimeError("Candidate embeddings have not been indexed")
        user_embeddings = self.user_tower(user_features)
        count = min(k or config.TOP_K, len(self.candidate_item_ids))
        scores, indices = torch.topk(
            user_embeddings @ self.candidate_embeddings.T, k=count, dim=1
        )
        recommended_ids = [
            [self.candidate_item_ids[index] for index in row]
            for row in indices.detach().cpu().tolist()
        ]
        return scores, recommended_ids

    def checkpoint_payload(self):
        state_dict = self.state_dict()
        state_dict.pop("candidate_embeddings", None)
        return {
            "embedding_dim": self.embedding_dim,
            "vocabularies": self.vocabularies,
            "state_dict": state_dict,
        }

    def save(self, path):
        path = Path(path)
        if path.suffix != ".pt":
            path.mkdir(parents=True, exist_ok=True)
            path = path / "model.pt"
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
        payload = self.checkpoint_payload()
        if self.candidate_embeddings is not None:
            payload["candidate_embeddings"] = self.candidate_embeddings.cpu()
            payload["candidate_item_ids"] = self.candidate_item_ids
        torch.save(payload, path)

    @classmethod
    def load(cls, path, map_location="cpu"):
        path = Path(path)
        if path.is_dir():
            path = path / "model.pt"
        payload = torch.load(path, map_location=map_location, weights_only=True)
        model = cls(
            embedding_dim=payload["embedding_dim"],
            vocabularies=payload["vocabularies"],
        )
        model.load_state_dict(payload["state_dict"])
        if "candidate_embeddings" in payload:
            model.set_candidates(
                payload["candidate_embeddings"], payload["candidate_item_ids"]
            )
        return model
