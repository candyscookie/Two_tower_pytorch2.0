import sys
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from src import config

DATA_DIR = config.DATA_DIR

CSV_FILES = [
    "articles.csv",
    "customers.csv",
    "transactions_train.csv",
    "sample_submission.csv",
]


def convert_csv_to_parquet(csv_file_name):
    csv_path = DATA_DIR / csv_file_name
    parquet_file_name = csv_file_name.replace(".csv", ".parquet")
    parquet_path = DATA_DIR / parquet_file_name

    print(f"Converting {csv_path} to {parquet_path}...")

    # Chunked reading for large files (transactions)
    if "transactions_train.csv" in csv_file_name:
        reader = pd.read_csv(csv_path, chunksize=100000)
        writer = None
        for i, chunk in enumerate(reader):
            table = pa.Table.from_pandas(chunk)
            if i == 0:
                # For the first chunk, create the ParquetWriter
                writer = pq.ParquetWriter(parquet_path, table.schema)
            else:
                # For subsequent chunks, append to the existing file
                writer.write_table(table)
        if writer:
            writer.close()
    else:
        df = pd.read_csv(csv_path)
        df.to_parquet(parquet_path, index=False)

    print(f"Successfully converted {csv_file_name} to {parquet_file_name}.")


if __name__ == "__main__":
    missing_files = [
        file_name for file_name in CSV_FILES if not (DATA_DIR / file_name).is_file()
    ]
    if missing_files:
        missing_list = ", ".join(missing_files)
        raise FileNotFoundError(
            f"Missing required CSV files in {DATA_DIR}: {missing_list}"
        )

    for csv_file in CSV_FILES:
        convert_csv_to_parquet(csv_file)
