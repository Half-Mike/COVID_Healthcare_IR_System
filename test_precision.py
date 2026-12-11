
from precision import calculate_precision


# Example relevance judgements for the top 5 documents
relevance_scores = [1, 1, 0, 1, 0]

# Calculate Precision@5
score = calculate_precision(relevance_scores, 5)

print("Precision@5:", score)
print("Precision percentage:", score * 100, "%")
