"""Week 4 page: simulated online experiment (team-draft interleaving)."""

import random

import pandas as pd
import streamlit as st

from app_shared import get_qrels, get_rankers, header
from interleaving import run_experiment, team_draft_interleave
from week4_config import QUERIES, TOP_K, relevance_lookup


rankers = get_rankers()
qrels = get_qrels()
relevance = relevance_lookup(qrels)

header("Online experiment: team-draft interleaving")
st.markdown(
    "In a live system each user gets **one merged list** built from both rankers. "
    "Clicks are credited to the ranker that placed the document. "
    "Here users are **simulated**: they look less at lower ranks and click relevant documents more often."
)

query_id = st.selectbox("Example query", list(QUERIES), format_func=lambda q: f"{q} - {QUERIES[q]}")
seed = st.number_input("Random seed for the example list", value=1, step=1)

list_a = [r["id"] for r in rankers["TF-IDF"].search(QUERIES[query_id], top_k=TOP_K)]
list_b = [r["id"] for r in rankers["BM25"].search(QUERIES[query_id], top_k=TOP_K)]
merged = team_draft_interleave(list_a, list_b, rng=random.Random(int(seed)))

st.markdown("**One merged list a user would see**")
st.dataframe(
    pd.DataFrame([
        {
            "Rank": rank,
            "Document": doc.replace(".docx", ""),
            "Placed by": "A (TF-IDF)" if team == "A" else "B (BM25)",
            "Relevance": relevance.get((query_id, doc), 0),
        }
        for rank, (doc, team) in enumerate(merged, start=1)
    ]),
    hide_index=True,
    width="stretch",
)

sessions = st.slider("Simulated sessions per query", 100, 5000, 1000, step=100)

if st.button("Run interleaving experiment"):
    results = pd.DataFrame(
        run_experiment(rankers["TF-IDF"], rankers["BM25"], sessions_per_query=sessions, qrels=qrels)
    ).set_index("Query")

    st.dataframe(results.round(3), width="stretch")
    st.bar_chart(results["B win share"])
    st.caption("B win share above 0.5 means users preferred BM25. "
               "p < 0.05 (sign test) means the preference is unlikely to be chance.")
