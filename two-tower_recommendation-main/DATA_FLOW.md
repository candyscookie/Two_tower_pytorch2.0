# Project Data Flow

This document details the data lifecycle throughout the project pipeline, from raw file ingestion to final submission generation.

---

## 1. Data Splits & Periods

The pipeline enforces a strict temporal split strategy to prevent **Data Leakage**. The reference date (Max Date) is the last available date in the transaction dataset (`2020-09-22`).

| Windoow         | Period                       | Days | Description                                                                            |
| :-------------- | :--------------------------- | :--- | :------------------------------------------------------------------------------------- |
| **Validation**  | `2020-09-16` to `2020-09-22` | 7    | Reserved window for model evaluation. Simulates the submission week.                   |
| **Training**    | `2019-09-16` to `2020-09-15` | 365  | History used to train the Two-Tower and Baseline models. Ends 1 day before validation. |
| **Fine-Tuning** | `2020-08-17` to `2020-09-15` | 30   | Recent training subset used to refine the "user tower" to capture short-term trends.   |

### Model Data Usage

- **Baseline (Popularity):**

  - **Training:** All transactions prior to `2020-09-16`.
  - **Evaluation:** `Validation` (MAP@12).

- **Stage 1: Two-Tower (Retrieval):**

  - **Training:** `Training` Parquet rows streamed into PyTorch batches.
  - **Monitoring:** `Validation` dataset (loss check only, not used for gradient updates).
  - **Evaluation:** Candidate retrieval for `Validation` users.

- **Stage 2: Ranker (CatBoost):**
  - **Data Generation:** Uses the trained Two-Tower model to generate candidates for the `Validation` window.
  - **Target:** Intersects candidates with actual purchases from the `Validation` window.
  - **Ranker Training:** Random split (80/20) of this enriched validation dataset.
    - _Note:_ The Ranker accesses validation data during its training. This is acceptable here as the final goal is Kaggle submission, but local "2-Stage" MAP@12 may show optimistic bias.

---

## 2. Preprocessing (`src/data/preprocessing.py`)

Transforms raw data into optimized formats for training and validation, and performs feature engineering.

### Input Files

- `src/data/articles.parquet`: Metadata for all products.
- `src/data/customers.parquet`: Metadata for all customers.
- `src/data/transactions_train.parquet`: Complete transaction history.

### Operations

1.  **Temporal Filtering:** Loads available transaction history (subject to configuration limits).
2.  **Merge:** Enriches transactions with `articles` and `customers` data.
3.  **Feature Engineering (Historical):**
    - Calculates `num_previous_purchases`, `avg_price_last_5_purchases`.
    - **Advanced Features:**
      - `tenure`: Days since first purchase (Loyalty).
      - `purchase_cycle`: Average purchase frequency (Pacing).

### Output Files

- `src/data/processed/train.parquet`: Transformed training data.
- `src/data/processed/validation.parquet`: Transformed validation data.
- `src/data/processed/user_ids.npy`: Array of all unique user IDs.
- `src/data/processed/item_ids.npy`: Array of all unique item IDs.
- `src/data/processed/*_scaler.joblib`: Saved scalers.
- `src/data/processed/*_vocab.npy`: Saved vocabularies.

---

## 3. PyTorch Data Loading (`src/data/torch_dataset.py`)

Streams interaction rows from processed Parquet files into PyTorch `DataLoader` batches. No intermediate training data files are generated.

### Input Files

- `src/data/processed/train.parquet`
- `src/data/processed/validation.parquet`
- `src/data/processed/image_features.parquet`: Image vectors (pre-calculated ResNet embeddings).

### Operations

1.  Loads image vectors into an in-memory dictionary (`article_id` -> `vector`).
2.  Reads Parquet row batches for training, validation, and fine-tuning.
3.  Retrieves the corresponding image vector for each purchased article.
4.  Collates categorical, numeric, and image features into PyTorch tensors.

---

## 4. Baseline Model (`src/models/baseline.py`)

Calculates a popularity benchmark for comparison.

### Input Files

- `src/data/transactions_train.parquet`: Raw transaction data.
- `src/data/processed/validation.parquet`: Used only to retrieve the user list and ground truth purchases for evaluation.

### Operations

1.  **Leakage Prevention:** Filters `transactions_train.parquet` keeping strictly transactions before the validation start date (`t_dat < split_date`).
2.  Computes the 12 most frequent items in this filtered subset.
3.  Generates predictions (the same 12 items) for all validation users.

### Output

- MAP@12 Score (logged to MLflow/Console).

---

## 5. Two-Tower Training (`src/pipelines/training.py`)

Trains the Deep Learning retrieval model.

### Input Files

- `src/data/processed/train.parquet`: **Training Data.**
- `src/data/processed/validation.parquet`: **Validation Data (loss monitoring).**
- `src/data/processed/fine_tune.parquet`: **Recent training data for fine-tuning.**
- `src/data/processed/item_ids.npy`: Candidate universe.
- `src/data/processed/image_features.parquet`: Visual features for candidates.
- `src/data/articles.parquet`: Candidate metadata (Product Type, Color, Department, etc.).

### Operations

1.  Streams Parquet row groups through PyTorch `IterableDataset`/`DataLoader`.
2.  Constructs the **Candidate Dataset** by joining `item_ids`, `articles`, and `image_features`.
3.  Trains the `TwoTowerModel` for the configured epochs (Base Training).
4.  **Fine-Tuning:**
    - Loads best weights from base training.
    - Reduces Learning Rate (e.g., 0.01).
    - Trains for additional epochs using **only** recent data (last 30 days).
5.  Saves final best weights.
6.  **Indexing:** Passes all candidates through the trained "Item Tower" and stores their embeddings for vectorized top-K inference.

### Output Files

- `models/checkpoints/best_weights.pt`: Intermediate PyTorch weights.
- `models/two_tower_model/model.pt`: PyTorch weights, vocabularies, and indexed candidate embeddings.

---

## 6. Inference & Evaluation (`src/pipelines/inference.py`)

Evaluates the trained model.

### Input Files

- `models/two_tower_model/`: Trained model.
- `src/data/processed/validation.parquet`: Validation data (User features + Ground truth).

### Operations

1.  Loads the model.
2.  Extracts features for unique users in the validation file.
3.  Generates recommendations (Top 12) using vectorized PyTorch similarity search.
4.  Compares with actual purchases and calculates MAP@12.

### Output

- MAP@12 Score.

---

## 7. Candidate Generation (`src/data/candidate_generation.py`)

Generates top-K candidates per user using the trained Two-Tower model.

### Input Files

- `models/two_tower_model/`: Trained Two-Tower model.
- `src/data/processed/validation.parquet`: Validation user features.

### Operations

1.  Loads the Two-Tower model.
2.  Generates top-K candidates (default: K=100) for each user.
3.  Calculates `retrieval_score` and `retrieval_rank` for each candidate.

### Output Files

- `src/data/processed/candidates.parquet`: Columns: `customer_id`, `article_id`, `retrieval_score`, `retrieval_rank`.

---

## 8. Ranker Tuning (`src/pipelines/tune_ranker.py`)

Hyperparameter optimization with Optuna.

### Input Files

- `src/data/processed/candidates.parquet`
- `src/data/processed/validation.parquet`

### Operations

1.  Sampling: Creates a data subset for fast tuning.
2.  Optuna: Executes N trials to minimize `Logloss`.
3.  Parameters: `depth`, `learning_rate`, `l2_leaf_reg`.

### Output

- `models/ranker_best_params.json`: JSON containing the best configuration.

---

## 9. Ranker Training (`src/pipelines/ranking.py`)

Trains the CatBoost model for candidate re-ranking.

### Input Files

- `src/data/processed/candidates.parquet`: Candidates generated by Two-Tower.
- `src/data/processed/validation.parquet`: Ground truth (actual purchases) + Two-Tower features.
- `src/data/customers.parquet`: Demographic features.
- `src/data/articles.parquet`: Item features.

### Operations

1.  Merges candidates with ground truth (target: 1=purchased, 0=not purchased).
2.  Feature engineering: Merges user and item features.
3.  Trains `CatBoostClassifier` with early stopping.

### Output Files

- `models/catboost_ranker.cbm`: Trained CatBoost model.
- `models/ranker_best_params.json`: Best hyperparameters (if tuning was executed).

---

## 10. Final Evaluation (`src/pipelines/evaluation.py`)

Evaluates the complete system (Two-Tower + Ranker).

### Input Files

- `models/two_tower_model/`: Retrieval model.
- `models/catboost_ranker.cbm`: Ranking model.
- `src/data/processed/validation.parquet`: Validation data.

### Operations

1.  Generates candidates with Two-Tower.
2.  Re-ranks with CatBoost.
3.  Calculates final metrics (MAP@12) against ground truth.

### Output

- Final MAP@12 Score (logged to MLflow).

---

## 11. SHAP Analysis (`src/pipelines/analysis.py`)

Generates explanations for Ranker predictions.

### Input Files

- `models/catboost_ranker.cbm`: Trained model.
- `src/data/processed/candidates.parquet`: Candidate dataset with features.

### Operations

1.  Calculates SHAP values for a data subset.
2.  Generates feature importance and dependency plots.

### Output Files

- `plots/shap_summary.png`: SHAP summary plot.

---

## 12. Kaggle Submission (`src/pipelines/inference.py`)

Generates the final file for competition.

### Input Files

- `models/two_tower_model/`: Trained model.
- `src/data/sample_submission.parquet`: List of users requiring prediction.
- `src/data/customers.parquet`: Static user features (age, etc.).
- `src/data/processed/train.parquet`: Used to retrieve the most recent user history state (last purchase, purchase count, etc.).

### Operations

1.  Identifies target users in `sample_submission`.
2.  Fetches static features from `customers`.
3.  Fetches most recent dynamic features (history) from `train.parquet`.
4.  **Cold-Start:** Fills missing values with defaults (e.g., `num_previous_purchases = 0`, `age = mean`) for users with no history.
5.  Generates recommendations for all 1.37M users.

### Output Files

- `src/data/processed/submission.csv`: Formatted Kaggle submission file.
