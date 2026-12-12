"""
Ranker B: BM25 (Okapi BM25 via the rank-bm25 library).

Why BM25 as the second ranking strategy?
- It is the standard probabilistic baseline that most search engines start from.
- Compared with TF-IDF + cosine (Ranker A), it adds two ideas:
    1. Term-frequency saturation (k1): the 10th mention of "dexamethasone"
       adds far less score than the 1st, so long repetitive papers do not win
       just by repeating a word.
    2. Document-length normalisation (b): long documents are not rewarded
       simply for containing more words.

Score for document D and query Q (what rank-bm25 computes):
    score(D, Q) = sum over query terms t of
        IDF(t) * tf(t, D) * (k1 + 1) / (tf(t, D) + k1 * (1 - b + b * |D| / avgdl))

To keep the comparison fair, Ranker B uses exactly the same documents
(document_loader.py) and the same preprocessing (preprocessing.py) as
Michael's TF-IDF system. Only the scoring formula changes.
"""

from rank_bm25 import BM25Okapi

from document_loader import load_documents
from preprocessing import preprocess_text


class BM25Retrieval:

    def __init__(self, k1=1.5, b=0.75):

        # Same 24 Word documents as the TF-IDF system
        self.documents = load_documents()

        # Same preprocessing pipeline (lowercase, punctuation, stopwords)
        tokenized_documents = [
            preprocess_text(document["content"])
            for document in self.documents
        ]

        # k1 and b are the usual textbook defaults
        self.bm25 = BM25Okapi(tokenized_documents, k1=k1, b=b)

    def search(self, query, top_k=10):
        """
        Return results in the same format as InformationRetrieval.search()
        so both rankers can be used interchangeably by the evaluation code.
        """

        query_tokens = preprocess_text(query)
        scores = self.bm25.get_scores(query_tokens)

        # Highest score first
        ranked_indices = sorted(
            range(len(scores)),
            key=lambda index: scores[index],
            reverse=True
        )

        results = []

        for index in ranked_indices:

            score = float(scores[index])

            # Same rule as TF-IDF: skip documents with no match at all
            if score <= 0:
                continue

            results.append({
                "id": self.documents[index]["id"],
                "title": self.documents[index]["title"],
                "content": self.documents[index]["content"],
                "score": score
            })

            if len(results) == top_k:
                break

        return results
