"""Week 4 page: offline comparison of TF-IDF (A) and BM25 (B)."""

import pandas as pd
import streamlit as st

from app_shared import get_qrels, get_rankers, header
from compare_rankers import compare
from week4_config import QUERIES, TOP_K, group_lookup, relevance_lookup


rankers = get_rankers()
qrels = get_qrels()
relevance = relevance_lookup(qrels)
groups = group_lookup(qrels)

header("Ranker comparison: TF-IDF vs BM25")
st.markdown("Offline evaluation of both rankers with **Precision@5** and **nDCG@5** on the five assignment queries.")

table = compare(rankers, qrels)
numeric = ["P@5 TF-IDF", "P@5 BM25", "nDCG@5 TF-IDF", "nDCG@5 BM25"]

st.dataframe(table[numeric].round(3), width="stretch")
st.bar_chart(table.loc[list(QUERIES), numeric], stack=False)

st.markdown("**Look at a single query**")
query_id = st.selectbox("Query", list(QUERIES), format_func=lambda q: f"{q} - {QUERIES[q]}")

columns = st.columns(2)
for column, (name, ranker) in zip(columns, rankers.items()):
    with column:
        st.markdown(f"**{name}**")
        rows = [
            {
                "Rank": rank,
                "Document": result["title"],
                "Score": round(result["score"], 4),
                "Relevance": relevance.get((query_id, result["id"]), 0),
                "Group": groups.get((query_id, result["id"]), "unknown"),
            }
            for rank, result in enumerate(ranker.search(QUERIES[query_id], top_k=TOP_K), start=1)
        ]
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
