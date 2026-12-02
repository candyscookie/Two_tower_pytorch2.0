import random

import numpy as np
import pyarrow.parquet as pq
import torch
from torch.utils.data import DataLoader, Dataset, IterableDataset

from src.models.two_tower import (
    ITEM_CATEGORICAL_FEATURES,
    USER_CATEGORICAL_FEATURES,
    USER_NUMERIC_FEATURES,
)

INTERACTION_COLUMNS = list(
    dict.fromkeys(
        list(USER_CATEGORICAL_FEATURES)
        + list(USER_NUMERIC_FEATURES)
        + list(ITEM_CATEGORICAL_FEATURES)
    )
)


def collate_features(records):
    batch = {}
    for key in records[0]:
        values = [record[key] for record in records]
        if isinstance(values[0], str):
            batch[key] = values
        elif isinstance(values[0], np.ndarray):
            batch[key] = torch.as_tensor(np.stack(values), dtype=torch.float32)
        else:
            batch[key] = torch.as_tensor(values, dtype=torch.float32)
    return batch


def load_image_feature_map(path):
    image_features = {}
    parquet_file = pq.ParquetFile(path)
    for batch in parquet_file.iter_batches(
        columns=["article_id", "image_features"], batch_size=1024
    ):
        for row in batch.to_pylist():
            image_features[str(row["article_id"])] = np.asarray(
                row["image_features"], dtype=np.float32
            )
    return image_features


class ParquetInteractionDataset(IterableDataset):
    def __init__(self, path, image_feature_map, shuffle_buffer=0):
        super().__init__()
        self.path = path
        self.image_feature_map = image_feature_map
        self.shuffle_buffer = shuffle_buffer
        self.dummy_image = np.zeros(2048, dtype=np.float32)

    def _records(self):
        parquet_file = pq.ParquetFile(self.path)
        for batch in parquet_file.iter_batches(
            columns=INTERACTION_COLUMNS, batch_size=1024, use_threads=True
        ):
            for row in batch.to_pylist():
                for key in USER_CATEGORICAL_FEATURES:
                    row[key] = str(row[key] or "Unknown")
                for key in ITEM_CATEGORICAL_FEATURES:
                    row[key] = str(row[key] or "Unknown")
                row["image_features"] = self.image_feature_map.get(
                    row["article_id"], self.dummy_image
                )
                for key in USER_NUMERIC_FEATURES:
                    value = row[key]
                    row[key] = 0.0 if value is None or np.isnan(value) else float(value)
                yield row

    def __iter__(self):
        records = iter(self._records())
        if self.shuffle_buffer <= 1:
            yield from records
            return

        rng = random.Random()
        buffer = []
        for record in records:
            if len(buffer) < self.shuffle_buffer:
                buffer.append(record)
                continue
            index = rng.randrange(len(buffer))
            yield buffer[index]
            buffer[index] = record
        rng.shuffle(buffer)
        yield from buffer


class CandidateItemDataset(Dataset):
    def __init__(self, candidates_df):
        self.candidates_df = candidates_df.reset_index(drop=True)

    def __len__(self):
        return len(self.candidates_df)

    def __getitem__(self, index):
        row = self.candidates_df.iloc[index]
        item = {feature: str(row[feature]) for feature in ITEM_CATEGORICAL_FEATURES}
        item["image_features"] = np.asarray(row["image_features"], dtype=np.float32)
        return item


def create_dataloader(path, image_feature_map, batch_size, shuffle=False):
    dataset = ParquetInteractionDataset(
        path, image_feature_map, shuffle_buffer=1000 if shuffle else 0
    )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        collate_fn=collate_features,
        num_workers=0,
    )
