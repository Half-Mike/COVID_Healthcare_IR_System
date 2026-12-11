def calculate_precision(relevance_scores, k):

    # Select the top K relevance scores
    top_k = relevance_scores[:k]

    # Handle empty results
    if k <= 0:
        return 0.0

    # Count documents with relevance scores of 1 or 2
    relevant_documents = sum(
        1 for score in top_k if score >= 1
    )

    # Calculate Precision@K
    precision = relevant_documents / k

    return precision