"""Week 4 page: fairness of exposure by patient group."""

import pandas as pd
import streamlit as st

from app_shared import get_qrels, get_rankers, header
from fairness import exposure_table
from week4_config import QUERIES


rankers = get_rankers()
qrels = get_qrels()

header("Fairness: exposure by patient group")
st.markdown(
    "**Bias issue:** evidence about some patient groups (for example elderly patients) can be pushed down "
    "the results even when it is relevant.  \n"
    "**Exposure share** = how much top-5 attention a group gets (same position discount as nDCG).  \n"
    "**Merit share** = how much of the relevant evidence belongs to that group.  \n"
    "**Exposure ratio** = exposure / merit. 1.0 is fair; below 0.8 the group is flagged as under-exposed."
)

scope = st.selectbox(
    "Queries", ["All queries"] + list(QUERIES),
    format_func=lambda q: q if q == "All queries" else f"{q} - {QUERIES[q]}",
)
query_ids = None if scope == "All queries" else [scope]

columns = st.columns(2)
tables = {}
for column, (name, ranker) in zip(columns, rankers.items()):
    with column:
        st.markdown(f"**{name}**")
        tables[name] = exposure_table(ranker, qrels, query_ids=query_ids)
        st.dataframe(tables[name].round(3), width="stretch")

st.bar_chart(
    pd.DataFrame({
        "Merit": tables["TF-IDF"]["Merit share"],
        "Exposure TF-IDF": tables["TF-IDF"]["Exposure share"],
        "Exposure BM25": tables["BM25"]["Exposure share"],
    }),
    stack=False,
)
