from ndcg import calculate_ndcg


# Example graded relevance judgements
relevance_scores = [3, 2, 0, 1, 0]

# Calculate NDCG@5
score = calculate_ndcg(relevance_scores, 5)

print("NDCG@5:", round(score, 4))
print("NDCG percentage:", round(score * 100, 2), "%")