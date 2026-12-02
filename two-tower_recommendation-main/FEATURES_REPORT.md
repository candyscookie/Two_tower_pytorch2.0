# Two-Tower Model Features Report

This document details the variables and features used in the recommendation model, including their source, definition code, and mathematical explanation.

---

## 1. Feature Engineering Principles (Anti-Leakage)

**Static Snapshot Rule:**
Since inference and submission cover a future window of **7 days** (without intermediate feedback), all features must be calculated as a **static snapshot** at the moment immediately preceding the window start.

- **Training:** For a transaction at $t$, features strictly consider history $< t$.
- **Inference/Validation:** For the window $[T_{start}, T_{end}]$, features are "frozen" based on the state at $T_{start} - 1$. Dynamic updates (e.g., "days since last purchase") do not occur within the 7-day window.

---

## 2. User Tower

**Objective:** Project the user into a dense vector space $R^{32}$.

### Categorical Features (Embeddings)

Mathematically, an embedding is a lookup function $E: V \rightarrow R^d$, where $V$ is the vocabulary and $d=32$.

| Feature                      | Source File                 | Definition Code (Model)                                           | Mathematical Explanation                                                        |
| :--------------------------- | :-------------------------- | :---------------------------------------------------------------- | :------------------------------------------------------------------------------ |
| **`customer_id`**            | `src/data/customers.parquet`    | `CategoricalEmbedding(user_ids.npy, 32)`                          | $v_{user} = E_{user}(id)$                                                       |
| **`fashion_news_frequency`** | `src/data/customers.parquet`    | `CategoricalEmbedding(fashion_news_frequency_vocab.npy, 32)`      | $v_{news} = E_{news}(freq)$                                                     |
| **`club_member_status`**     | `src/data/customers.parquet`    | `CategoricalEmbedding(club_member_status_vocab.npy, 32)`          | $v_{club} = E_{club}(status)$                                                   |
| **`sales_channel_id`**       | `src/data/customers.parquet`    | `CategoricalEmbedding(sales_channel_id_vocab.npy, 32)`            | $v_{channel} = E_{channel}(channel)$                                            |
| **`category_affinity`**      | `src/data/preprocessing.py` | `CategoricalEmbedding(category_affinity_vocab.npy, 32)`           | $v_{affinity} = E_{affinity}(\text{argmax}_c \sum w_t \cdot \mathbb{I}(c_t=c))$ |

### Numerical Features (Dense)

These features undergo a linear transformation followed by bias: $y = Wx + b$, where $W \in R^{32 \times 1}$.

| Feature                          | Source File                 | Definition Code (Preprocessing)               | Mathematical Explanation                                                    | Definition Code (Model)                    |
| :------------------------------- | :-------------------------- | :-------------------------------------------- | :-------------------------------------------------------------------------- | :----------------------------------------- |
| **`age_scaled`**                 | `src/data/customers.parquet`    | `scaler.fit_transform(train_df[['age']])`     | $x_{age} = \frac{age - \mu}{\sigma}$ (Z-Score)                              | `nn.Linear(1, 32)(age_scaled)`    |
| **`num_previous_purchases`**     | `src/data/preprocessing.py` | `grouped.cumcount()`                          | Cumulative counter $c_t = \sum_{i=1}^{t-1} 1$                               | `nn.Linear(1, 32)(num_purchases)` |
| **`time_since_last_purchase`**   | `src/data/preprocessing.py` | `df["t_dat"] - grouped["t_dat"].shift(1)`     | Time delta $\Delta t = t_i - t_{i-1}$ (days)                                | `nn.Linear(1, 32)(time_since)`    |
| **`avg_price_last_5_purchases`** | `src/data/preprocessing.py` | `grouped["price"].rolling(5).mean().shift(1)` | Moving average $\bar{p}_t = \frac{1}{k} \sum_{j=1}^{k} p_{t-j}$ where $k=5$ | `nn.Linear(1, 32)(avg_price)`     |
| **`tenure_scaled`**              | `src/data/preprocessing.py` | `(t_dat - min(t_dat)).dt.days`                | $x_{tenure} = t_{curr} - t_{first}$                                         | `nn.Linear(1, 32)(tenure)`        |
| **`purchase_cycle_scaled`**      | `src/data/preprocessing.py` | `(max(t) - min(t)) / (count - 1)`             | $\Delta t_{avg} = \frac{t_{last} - t_{first}}{N-1}$                         | `nn.Linear(1, 32)(cycle)`         |
| **`basket_size_scaled`**         | `src/data/preprocessing.py` | `count / num_unique_dates`                    | $B = \frac{N_{items}}{N_{trans}}$                                           | `nn.Linear(1, 32)(basket)`        |
| **`price_sensitivity_scaled`**   | `src/data/preprocessing.py` | `mean(price / global_avg_price_category)`     | $S = \frac{1}{N} \sum \frac{p_i}{\bar{p}_{cat}}$                            | `nn.Linear(1, 32)(sensitivity)`   |
| **`month_sin_scaled`**           | `src/data/preprocessing.py` | `sin(2 * pi * month / 12)`                    | $x_{sin} = \sin(\frac{2\pi m}{12})$                                         | `nn.Linear(1, 32)(sin)`           |
| **`month_cos_scaled`**           | `src/data/preprocessing.py` | `cos(2 * pi * month / 12)`                    | $x_{cos} = \cos(\frac{2\pi m}{12})$                                         | `nn.Linear(1, 32)(cos)`           |

### User Tower Fusion

All vector representations are concatenated and passed through a final dense layer.

$$
h_{user} = \text{Dense}([v_{user}, v_{news}, \dots, \text{Dense}(x_{age}), \dots])
$$

---

## 3. Item Tower

**Objective:** Project the item into the same vector space $R^{32}$.

### Categorical Features

| Feature                           | Source File             | Definition Code (Model)                                                | Mathematical Explanation             |
| :-------------------------------- | :---------------------- | :--------------------------------------------------------------------- | :----------------------------------- |
| **`article_id`**                  | `src/data/articles.parquet` | `CategoricalEmbedding(item_ids.npy, 32)`                          | $v_{item} = E_{item}(id)$            |
| **`product_type_name`**           | `src/data/articles.parquet` | `CategoricalEmbedding(product_type_name_vocab.npy, 32)`           | $v_{type} = E_{type}(type)$          |
| **`colour_group_name`**           | `src/data/articles.parquet` | `CategoricalEmbedding(colour_group_name_vocab.npy, 32)`            | $v_{color} = E_{color}(color)$       |
| **`perceived_colour_value_name`** | `src/data/articles.parquet` | `CategoricalEmbedding(perceived_colour_value_name_vocab.npy, 32)` | $v_{tone} = E_{tone}(tone)$          |
| **`graphical_appearance_name`**   | `src/data/articles.parquet` | `CategoricalEmbedding(graphical_appearance_name_vocab.npy, 32)`   | $v_{pattern} = E_{pattern}(pattern)$ |
| **`department_name`**             | `src/data/articles.parquet` | `CategoricalEmbedding(department_name_vocab.npy, 32)`             | $v_{dept} = E_{dept}(dept)$          |
| **`index_group_name`**            | `src/data/articles.parquet` | `CategoricalEmbedding(index_group_name_vocab.npy, 32)`             | $v_{group} = E_{group}(group)$       |
| **`section_name`**                | `src/data/articles.parquet` | `CategoricalEmbedding(section_name_vocab.npy, 32)`                | $v_{section} = E_{section}(section)$ |

### Visual Features

| Feature              | Source File                             | Mathematical Explanation                                                      | Definition Code (Model)                                                                                                   |
| :------------------- | :-------------------------------------- | :---------------------------------------------------------------------------- | :------------------------------------------------------------------------------------------------------------------------ |
| **`image_features`** | `src/data/processed/image_features.parquet` | Latent vector $v_{img} \in R^{2048}$ extracted from ResNet penultimate layer. | `nn.Linear(2048, 32)(image_features)` <br> Linear projection $W_{img} v_{img} + b$ to reduce 2048 to 32 dimensions. |

### Item Tower Fusion

$$
h_{item} = \text{Dense}([v_{item}, v_{type}, v_{color}, v_{tone}, v_{pattern}, v_{dept}, v_{group}, v_{section}, \text{Dense}(v_{img})])
$$

---

## 4. Affinity Score (Matching)

The final model calculates interaction probability (score) via the dot product between the resulting vectors from both towers.

$$
\text{Score}(u, i) = \langle h_{user}, h_{item} \rangle = \sum_{k=1}^{32} h_{user}^{(k)} \cdot h_{item}^{(k)}
$$

During training, this score is maximized for positive pairs (user purchased item) and minimized for negative pairs (in-batch negatives), adjusted by temperature $\tau$:

$$
L = -\log \frac{\exp(s(u, i) / \tau)}{\sum_{j \in \text{batch}} \exp(s(u, j) / \tau)}
$$

---

## 5. Stage 2: CatBoost Ranker

The ranker re-orders the top-K candidates generated by the Two-Tower model to produce the final 12 recommendations.

### Retrieval Features (Two-Tower Output)

| Feature               | Description                                                    |
| :-------------------- | :------------------------------------------------------------- |
| **`retrieval_score`** | Two-Tower Score $s(u, i) = \langle h_{user}, h_{item} \rangle$ |
| **`retrieval_rank`**  | Item position in Two-Tower ranking (1 to K)                    |

### User Features (Reused from Two-Tower)

| Feature                          | Source            | Description                            |
| :------------------------------- | :---------------- | :------------------------------------- |
| **`tenure_scaled`**              | Preprocessing     | Days since first purchase (normalized) |
| **`purchase_cycle_scaled`**      | Preprocessing     | Average purchase frequency             |
| **`basket_size_scaled`**         | Preprocessing     | Items per transaction                  |
| **`price_sensitivity_scaled`**   | Preprocessing     | Relative price sensitivity             |
| **`num_previous_purchases`**     | Preprocessing     | Count of previous purchases            |
| **`avg_price_last_5_purchases`** | Preprocessing     | Average price of last 5 purchases      |
| **`category_affinity`**          | Preprocessing     | Preferred category (categorical)       |
| **`age`**                        | customers.parquet | Customer age                           |
| **`FN`**                         | customers.parquet | Newsletter flag                        |
| **`Active`**                     | customers.parquet | Activity status                        |

### Item Features

| Feature                  | Source           | Description                  |
| :----------------------- | :--------------- | :--------------------------- |
| **`product_type_name`**  | articles.parquet | Product type (e.g., T-shirt) |
| **`product_group_name`** | articles.parquet | Product group                |
| **`department_name`**    | articles.parquet | Department                   |
| **`colour_group_name`**  | articles.parquet | Color group                  |
| **`section_name`**       | articles.parquet | Store section                |

### Model Details

CatBoost Classifier with binary target (1 = purchased, 0 = not purchased). Hyperparameters tuned via Optuna:

- `iterations`: 50-300
- `learning_rate`: 0.01-0.2
- `depth`: 4-8
