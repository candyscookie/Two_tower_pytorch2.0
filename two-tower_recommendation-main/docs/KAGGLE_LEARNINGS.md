# Learnings from Kaggle Top Solutions

**Competition:** H&M Personalized Fashion Recommendations
**Date:** December 2025

---

## 1. Overview of Winning Strategies

The top solutions in this competition converged on a **Two-Stage Architecture (Recall + Ranking)**, confirming that this is the industry standard for large-scale recommender systems. However, the winners differentiated themselves through **Recall Diversity** and **Feature Engineering depth**, rather than just model complexity.

### The "Magic" Formula

$$ \text{Winning Solution} = \text{Multiple Recall Sources} + \text{Advanced Gradient Boosting (CatBoost/LGBM)} + \text{Post-Processing} $$

---

## 2. Key Learnings by Rank

### 1st Place Solution (Team: Senkin13)

- **Architecture:** A massive ensemble of rankers.
- **Recall Strategy:** They didn't rely on a single retrieval model. Instead, they aggregated candidates from:
  - **Binary Recall:** Simple co-occurrence matrices.
  - **ItemCF:** Item-Item similarity based on purchase history.
  - **UserCF:** User-User similarity.
  - **Trending:** Popular items in the last 24h, 48h, and 1 week.
- **Optimization:** Used **TreeLite** to compile LightGBM models into C++ code for faster inference, allowing them to score more candidates within the time limit.
- **Takeaway:** _Recall Diversity is King._ A single Two-Tower model misses simple signals that a basic "Recently Viewed" logic captures instantly.

### 2nd Place Solution

- **Focus:** Heavy Feature Engineering on the "Last Purchase".
- **Key Insight:** The most predictive signal for the _next_ purchase is the _immediately preceding_ purchase. They built specific features comparing the candidate item to the user's last bought item (e.g., "Is this the same color as the last shirt?").
- **Data Augmentation:** Used a sliding window approach to generate training data, effectively multiplying the dataset size by 10x-20x.

### 3rd Place Solution (Team: Sirius)

- **Key Differentiator:** **BPR (Bayesian Personalized Ranking) Matrix Factorization**.
- **Methodology:** While most teams used Gradient Boosting for everything, Sirius explicitly trained a Matrix Factorization model to capture latent user-item interactions.
- **Impact:** The BPR score was the single most vital feature in their Ranker, boosting their score significantly.
- **Takeaway:** _Latent Factors matter._ Explicit features (Age, Price) are good, but mathematical embeddings (MF) capture hidden preferences better.

### 4th - 6th Place Solutions

- **Hard2Rec (6th):**
  - **Trend Correction:** adjusted probability scores based on the item's global sales trend. If an item is dying out (sales dropping), they manually penalized its score.
  - **Release Date Feature:** Calculated the "Age" of an item (Days since first sale) to bias recommendations towards newer collections (Fast Fashion logic).

---

## 3. Comparison: Project vs. Winning Solutions

| Component     | Project Approach          | Winning Approaches                                       | Gap Analysis                                                              |
| :------------ | :------------------------ | :------------------------------------------------------- | :------------------------------------------------------------------------ |
| **Retrieval** | Single Source (Two-Tower) | **Multi-Source** (Two-Tower, ItemCF, BPR, Trending)      | **High** - Simple heuristics are required to complement the neural model. |
| **Ranking**   | CatBoost (GPU)            | CatBoost/LGBM Ensembles                                  | Medium - Current model choice is solid, but lacks ensemble diversity.     |
| **Features**  | Behavioral + Visual       | **Interaction-Specific** (Last Item Delta, Release Date) | High - "Session" context is currently missing.                            |
| **Training**  | Sliding Window (Single)   | Sliding Window (Multiple Weeks)                          | Low - The core concept is implemented.                                    |

---
