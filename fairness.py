"""
Fairness / bias check: do patient groups get exposure in proportion to
how relevant their documents are?

The bias issue (healthcare): evidence about some patient groups (elderly,
children, pregnant women) is often under-represented in search results,
even when it is relevant. A clinician asking about elderly patients who
only sees adult-trial papers is being served a biased list.

Detection and measurement (per ranker, over the top 5):
1. Exposure: a document at rank r gets attention 1 / log2(r + 1), the same
   position discount used in nDCG (Singh & Joachims, 2018 use this idea).
   A group's exposure is the sum over its documents in the top 5.
2. Merit: a group's share of the total relevance grades for that query
   (how much of the useful evidence actually belongs to that group).
3. Exposure ratio = exposure share / merit share.
      1.0  -> fair (attention matches usefulness)
      < 0.8 -> group under-exposed (flagged)
      > 1.25 -> group over-exposed
   The 0.8 threshold follows the common "four-fifths rule" for disparate impact.

The bias_group labels come from the relevance judgements CSV.
"""

import math
from collections import defaultdict

import pandas as pd

from week4_config import QUERIES, TOP_K, load_qrels, group_lookup


UNDER_EXPOSED = 0.8
OVER_EXPOSED = 1.25


def position_weight(rank):
    """Attention a user gives to rank r (1-based)."""
    return 1 / math.log2(rank + 1)


def group_exposure(retrieved_ids, query_id, groups):
    """Sum of position weights per bias_group for one ranked list."""

    exposure = defaultdict(float)
    for rank, document_id in enumerate(retrieved_ids[:TOP_K], start=1):
        exposure[groups.get((query_id, document_id), "unknown")] += position_weight(rank)
    return exposure


def group_merit(qrels, query_id):
    """Sum of relevance grades per bias_group for one query."""

    subset = qrels[qrels["query_id"] == query_id]
    return subset.groupby("bias_group")["relevance"].sum().to_dict()


def exposure_table(ranker, qrels=None, query_ids=None):
    """
    Exposure vs merit per group for one ranker.

    query_ids: limit to some queries (e.g. ["Q5"]); default is all five,
    with exposure and merit summed across queries.
    """

    qrels = qrels if qrels is not None else load_qrels()
    groups = group_lookup(qrels)
    query_ids = query_ids or list(QUERIES)

    total_exposure = defaultdict(float)
    total_merit = defaultdict(float)

    for query_id in query_ids:
        results = ranker.search(QUERIES[query_id], top_k=TOP_K)
        ids = [r["id"] for r in results]

        for group, value in group_exposure(ids, query_id, groups).items():
            total_exposure[group] += value
        for group, value in group_merit(qrels, query_id).items():
            total_merit[group] += value

    exposure_sum = sum(total_exposure.values()) or 1.0
    merit_sum = sum(total_merit.values()) or 1.0

    rows = []
    for group in sorted(set(total_exposure) | set(total_merit)):

        exposure_share = total_exposure[group] / exposure_sum
        merit_share = total_merit[group] / merit_sum

        # A group with no relevant documents has no fair target to compare to
        if merit_share == 0:
            ratio, status = None, "no relevant docs"
        else:
            ratio = exposure_share / merit_share
            if ratio < UNDER_EXPOSED:
                status = "under-exposed"
            elif ratio > OVER_EXPOSED:
                status = "over-exposed"
            else:
                status = "fair"

        rows.append({
            "Group": group,
            "Exposure share": exposure_share,
            "Merit share": merit_share,
            "Exposure ratio": ratio,
            "Status": status,
        })

    return pd.DataFrame(rows).set_index("Group")


if __name__ == "__main__":

    from retrieval import InformationRetrieval
    from retrieval_bm25 import BM25Retrieval

    pd.set_option("display.width", 200)
    rankers = {"TF-IDF": InformationRetrieval(), "BM25": BM25Retrieval()}

    for name, ranker in rankers.items():
        print(f"\n=== {name}: all queries ===")
        print(exposure_table(ranker).round(3).to_string())
        print(f"\n=== {name}: Q5 (elderly query) ===")
        print(exposure_table(ranker, query_ids=["Q5"]).round(3).to_string())
