import numpy as np


def apk(actual, predicted, k=12):
    """Computes the average precision at k."""
    if len(predicted) > k:
        predicted = predicted[:k]

    score = 0.0
    num_hits = 0.0

    for i, p in enumerate(predicted):
        if p in actual and p not in predicted[:i]:
            num_hits += 1.0
            score += num_hits / (i + 1.0)

    if not actual:
        return 0.0

    return score / min(len(actual), k)


def mapk(actual, predicted, k=12):
    """Computes the mean average precision at k."""
    return np.mean([apk(a, p, k) for a, p in zip(actual, predicted)])


def precision_at_k(actual, predicted, k=12):
    """Computes precision at k for a single user."""
    if len(predicted) > k:
        predicted = predicted[:k]
    if not predicted:
        return 0.0
    return len(set(actual) & set(predicted)) / len(predicted)


def recall_at_k(actual, predicted, k=12):
    """Computes recall at k for a single user."""
    if len(predicted) > k:
        predicted = predicted[:k]
    if not actual:
        return 0.0
    return len(set(actual) & set(predicted)) / len(actual)


def dcg_at_k(relevances, k=12):
    """Computes DCG at k."""
    relevances = np.array(relevances[:k])
    if len(relevances) == 0:
        return 0.0
    return np.sum(relevances / np.log2(np.arange(2, len(relevances) + 2)))


def ndcg_at_k(actual, predicted, k=12):
    """Computes NDCG at k for a single user."""
    if len(predicted) > k:
        predicted = predicted[:k]

    # Create relevance scores (1 if item in actual, 0 otherwise)
    relevances = [1.0 if p in actual else 0.0 for p in predicted]

    dcg = dcg_at_k(relevances, k)

    # Ideal DCG: all relevant items at the top
    ideal_relevances = [1.0] * min(len(actual), k)
    idcg = dcg_at_k(ideal_relevances, k)

    if idcg == 0:
        return 0.0
    return dcg / idcg


def compute_all_metrics(actual_list, predicted_list, k=12):
    """
    Computes all metrics for a list of users.

    Args:
        actual_list: List of lists of actual items per user.
        predicted_list: List of lists of predicted items per user.
        k: Number of recommendations to consider.

    Returns:
        Dict with all metrics.
    """
    n = len(actual_list)

    map_score = mapk(actual_list, predicted_list, k)
    precision = np.mean(
        [precision_at_k(a, p, k) for a, p in zip(actual_list, predicted_list)]
    )
    recall = np.mean(
        [recall_at_k(a, p, k) for a, p in zip(actual_list, predicted_list)]
    )
    ndcg = np.mean([ndcg_at_k(a, p, k) for a, p in zip(actual_list, predicted_list)])

    return {
        f"MAP@{k}": map_score,
        f"Precision@{k}": precision,
        f"Recall@{k}": recall,
        f"NDCG@{k}": ndcg,
    }
