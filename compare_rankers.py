"""
Offline comparison of the two ranking strategies.

Ranker A: TF-IDF + cosine similarity (Michael's retrieval.py)
Ranker B: BM25 (retrieval_bm25.py)

Both are scored with Michael's existing precision.py and ndcg.py so the
numbers line up exactly with the Precision, nDCG and Comparison apps.

Run:  python compare_rankers.py
"""

import pandas as pd

from retrieval import InformationRetrieval
from retrieval_bm25 import BM25Retrieval
from precision import calculate_precision
from ndcg import calculate_ndcg
from week4_config import QUERIES, TOP_K, load_qrels, relevance_lookup


def build_rankers():
    """Create both rankers once (indexing is the slow part)."""
    return {
        "TF-IDF": InformationRetrieval(),
        "BM25": BM25Retrieval(),
    }


def evaluate_ranker(ranker, qrels, k=TOP_K):
    """
    Run every query through one ranker and return a DataFrame with
    Precision@k and nDCG@k per query.
    """

    lookup = relevance_lookup(qrels)
    rows = []

    for query_id, query_text in QUERIES.items():

        results = ranker.search(query_text, top_k=k)

        # Relevance grade of each retrieved document, in rank order.
        # Unjudged documents count as 0, same as Michael's apps.
        relevance_scores = [
            lookup.get((query_id, result["id"]), 0)
            for result in results
        ]

        # Ideal ranking uses all 24 judged documents for this query
        ideal_scores = qrels[qrels["query_id"] == query_id]["relevance"].tolist()

        rows.append({
            "Query": query_id,
            "Precision@5": calculate_precision(relevance_scores, k),
            "nDCG@5": calculate_ndcg(relevance_scores, k, ideal_scores),
            "Top-5 grades": relevance_scores,
        })

    return pd.DataFrame(rows)


def compare(rankers=None, qrels=None):
    """
    Side-by-side table: one row per query, columns for both rankers,
    plus a MEAN row at the bottom.
    """

    rankers = rankers or build_rankers()
    qrels = qrels if qrels is not None else load_qrels()

    tables = []

    for name, ranker in rankers.items():
        table = evaluate_ranker(ranker, qrels)
        table = table.rename(columns={
            "Precision@5": f"P@5 {name}",
            "nDCG@5": f"nDCG@5 {name}",
            "Top-5 grades": f"Grades {name}",
        })
        tables.append(table.set_index("Query"))

    combined = pd.concat(tables, axis=1)

    # Mean of the numeric columns only
    numeric = combined.select_dtypes("number")
    combined.loc["MEAN", numeric.columns] = numeric.mean()

    return combined


if __name__ == "__main__":

    pd.set_option("display.width", 200)
    result = compare()
    print(result.round(3).to_string())
