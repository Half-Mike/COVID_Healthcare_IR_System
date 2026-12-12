"""
Online evaluation: Team-Draft Interleaving (Radlinski, Kurup & Joachims, 2008).

In a live system, every user who searches gets ONE merged results list made
from Ranker A and Ranker B. Each document remembers which ranker ("team")
put it there. Whichever team's documents get more clicks wins that session.
Over many sessions, the ranker that wins more often is preferred.

We have no live users, so this file SIMULATES users:
- A user looks at rank r with probability 1 / log2(r + 1) (people look less
  further down the page, the same discount nDCG uses).
- If they look at a document, they click it with a probability that depends
  on its relevance grade from our judgements (CLICK_PROBABILITY below).
  Non-relevant documents still get a few clicks, because real users misclick.

This is a design demonstration, not a substitute for real click data.
Run:  python interleaving.py
"""

import math
import random

from scipy.stats import binomtest

from week4_config import QUERIES, TOP_K, load_qrels, relevance_lookup


# Chance a user clicks a document they looked at, by relevance grade
CLICK_PROBABILITY = {0: 0.05, 1: 0.50, 2: 0.90}


def team_draft_interleave(list_a, list_b, k=TOP_K, rng=random):
    """
    Merge two ranked lists of document ids.

    Each round, the team that has contributed fewer documents picks next
    (a coin flip breaks ties). A team always adds its highest-ranked document
    that is not already in the merged list.

    Returns a list of (document_id, team) pairs, team being "A" or "B".
    """

    merged = []
    used = set()
    picks = {"A": 0, "B": 0}
    remaining = {"A": list(list_a), "B": list(list_b)}

    while len(merged) < k:

        # Decide whose turn it is
        if picks["A"] < picks["B"]:
            team = "A"
        elif picks["B"] < picks["A"]:
            team = "B"
        else:
            team = "A" if rng.random() < 0.5 else "B"

        # Skip documents the other team already placed
        while remaining[team] and remaining[team][0] in used:
            remaining[team].pop(0)

        # If this team has run out, let the other team fill the slot
        if not remaining[team]:
            team = "B" if team == "A" else "A"
            while remaining[team] and remaining[team][0] in used:
                remaining[team].pop(0)
            if not remaining[team]:
                break

        document_id = remaining[team].pop(0)
        merged.append((document_id, team))
        used.add(document_id)
        picks[team] += 1

    return merged


def simulate_clicks(merged, relevance_of, rng=random):
    """
    Simulate one user looking at the merged list.
    relevance_of: function document_id -> relevance grade (0, 1, 2).
    Returns the list of ranks (1-based) that were clicked.
    """

    clicked = []

    for rank, (document_id, _team) in enumerate(merged, start=1):

        looked = rng.random() < 1 / math.log2(rank + 1)
        if not looked:
            continue

        grade = relevance_of(document_id)
        if rng.random() < CLICK_PROBABILITY.get(grade, 0.0):
            clicked.append(rank)

    return clicked


def session_winner(merged, clicked_ranks):
    """Credit each click to the team that placed that document."""

    credit = {"A": 0, "B": 0}
    for rank in clicked_ranks:
        credit[merged[rank - 1][1]] += 1

    if credit["A"] > credit["B"]:
        return "A"
    if credit["B"] > credit["A"]:
        return "B"
    return "tie"


def run_experiment(ranker_a, ranker_b, sessions_per_query=1000, seed=42, qrels=None):
    """
    Simulate many search sessions for every query.

    Returns one dict per query with win counts, the share of decided sessions
    won by B, and a two-sided sign test p-value (ties are left out, the
    standard way to analyse interleaving).
    """

    rng = random.Random(seed)  # fixed seed so results are repeatable
    qrels = qrels if qrels is not None else load_qrels()
    lookup = relevance_lookup(qrels)
    rows = []

    for query_id, query_text in QUERIES.items():

        list_a = [r["id"] for r in ranker_a.search(query_text, top_k=TOP_K)]
        list_b = [r["id"] for r in ranker_b.search(query_text, top_k=TOP_K)]

        def relevance_of(document_id, query_id=query_id):
            return lookup.get((query_id, document_id), 0)

        wins = {"A": 0, "B": 0, "tie": 0}

        for _ in range(sessions_per_query):
            merged = team_draft_interleave(list_a, list_b, rng=rng)
            clicked = simulate_clicks(merged, relevance_of, rng=rng)
            wins[session_winner(merged, clicked)] += 1

        decided = wins["A"] + wins["B"]
        p_value = binomtest(wins["B"], decided, 0.5).pvalue if decided else 1.0

        rows.append({
            "Query": query_id,
            "A wins": wins["A"],
            "B wins": wins["B"],
            "Ties": wins["tie"],
            "B win share": wins["B"] / decided if decided else 0.5,
            "p-value": p_value,
            "Identical lists": list_a == list_b,
        })

    return rows


if __name__ == "__main__":

    import pandas as pd

    from retrieval import InformationRetrieval
    from retrieval_bm25 import BM25Retrieval

    rows = run_experiment(InformationRetrieval(), BM25Retrieval())
    table = pd.DataFrame(rows).set_index("Query")

    print("A = TF-IDF, B = BM25, 1000 simulated sessions per query")
    print(table.round(3).to_string())
