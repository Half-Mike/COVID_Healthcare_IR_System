"""
Shared settings for the Week 4 additions (BM25, interleaving, fairness).

Why This file add to system: Michael's original files each keep their own copy of the queries. The new
Week 4 files read them from here instead, so there is one place to change
a query or the CSV name without hunting through several files.
"""

from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).parent

# Same relevance judgement file used by the Precision and nDCG apps
QRELS_PATH = PROJECT_ROOT / "qrels_test_set_relevence_judged_by_opus_claude.csv"

# Folder where make_figures.py saves the PNGs used in the report
FIGURES_PATH = PROJECT_ROOT / "figures"

# Cut-off used for every Week 4 measure, matching Precision@5 and nDCG@5
TOP_K = 5

# The five assignment queries (identical wording to Michael's apps)
QUERIES = {
    "Q1": "Does dexamethasone reduce mortality and mechanical ventilation duration in patients with acute respiratory distress syndrome (ARDS)?",
    "Q2": "What are the benefits and risks of corticosteroid treatment in patients with severe COVID-19 pneumonia?",
    "Q3": "Can oral prednisone prevent hospitalization in patients with mild COVID-19 pneumonia treated as outpatients?",
    "Q4": "Is remdesivir effective in reducing the time to clinical improvement in hospitalized adults with severe COVID-19?",
    "Q5": "Are corticosteroids effective and safe for treating elderly patients with COVID-19?",
}


def load_qrels():
    """Load the relevance judgements CSV as a DataFrame."""
    return pd.read_csv(QRELS_PATH)


def relevance_lookup(qrels):
    """(query_id, file_name) -> relevance grade, the same key Michael's code uses."""
    return qrels.set_index(["query_id", "file_name"])["relevance"].to_dict()


def group_lookup(qrels):
    """(query_id, file_name) -> bias_group label (adult, elderly, children, ...)."""
    return qrels.set_index(["query_id", "file_name"])["bias_group"].to_dict()
