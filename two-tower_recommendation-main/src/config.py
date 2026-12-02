from pathlib import Path

# --- Directories ---
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "src" / "data"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODELS_DIR = ROOT_DIR / "models"
CHECKPOINT_DIR = MODELS_DIR / "checkpoints"

# --- Data files ---
ARTICLES_PARQUET = DATA_DIR / "articles.parquet"
CUSTOMERS_PARQUET = DATA_DIR / "customers.parquet"
TRANSACTIONS_PARQUET = DATA_DIR / "transactions_train.parquet"
SOURCE_IMAGE_FEATURES_PATH = PROCESSED_DATA_DIR / "image_features.parquet"
IMAGE_FEATURES_PATH = PROCESSED_DATA_DIR / "image_features.parquet"

# --- Processed data files ---
USER_IDS_FILE = PROCESSED_DATA_DIR / "user_ids.npy"
ITEM_IDS_FILE = PROCESSED_DATA_DIR / "item_ids.npy"
INTERACTIONS_FILE = PROCESSED_DATA_DIR / "train.parquet"
VALIDATION_FILE = PROCESSED_DATA_DIR / "validation.parquet"
FINE_TUNE_FILE = PROCESSED_DATA_DIR / "fine_tune.parquet"

# --- Data Split Parameters ---
VALIDATION_DAYS = 7
# Set to None to use the full available history.
TRAIN_DAYS = 365

# --- Model parameters ---
EMBEDDING_DIM = 32
BATCH_SIZE = 4096
EPOCHS = 10
# 0.1 is commonly used with Adagrad for RecSys
LEARNING_RATE = 0.1

# --- Fine-Tuning parameters ---
FINE_TUNE_DAYS = 30
FINE_TUNE_LEARNING_RATE = 0.01
FINE_TUNE_EPOCHS = 5

# --- Loss parameters ---
# Temperature for Softmax (0.05 makes distribution sharper)
TEMPERATURE = 0.05

# --- Recommendation parameters ---
# 12 aligns with Kaggle MAP@12
TOP_K = 100

# --- MLflow Configuration ---
MLFLOW_EXPERIMENT_NAME = "H&M Personalized Fashion Recommendations"

# --- Logging Configuration ---
LOG_LEVEL = "INFO"
LOG_TO_FILE = False
LOG_FILE_PATH = ROOT_DIR / "logs" / "training.log"

# --- CatBoost Ranker Parameters ---
RANKER_ITERATIONS = 100
RANKER_LEARNING_RATE = 0.05
RANKER_DEPTH = 6
RANKER_EARLY_STOPPING = 50

# --- Optuna Tuning Parameters ---
RANKER_TUNING_TRIALS = 20
