
import math


def calculate_dcg(relevance_scores, k):

    dcg = 0.0

    # Calculate discounted cumulative gain
    for i, relevance in enumerate(relevance_scores[:k]):

        dcg += (2 ** relevance - 1) / math.log2(i + 2)

    return dcg


def calculate_ndcg(relevance_scores, k, ideal_relevance_scores):

    # Calculate actual DCG using retrieved documents
    dcg = calculate_dcg(relevance_scores, k)

    # Sort all relevance scores to obtain the ideal ranking
    ideal_scores = sorted(
        ideal_relevance_scores,
        reverse=True
    )

    # Calculate ideal DCG using all judged documents
    idcg = calculate_dcg(ideal_scores, k)

    # Avoid division by zero
    if idcg == 0:
        return 0.0

    return dcg / idcg