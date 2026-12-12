"""
Checks for the BM25 ranker. Run:  python test_bm25.py
Same plain-print style as Michael's tests, plus asserts so a failure is obvious.
"""

from retrieval_bm25 import BM25Retrieval


ir_system = BM25Retrieval()

# 1. All 24 documents are loaded
assert len(ir_system.documents) == 24, "Expected 24 documents"

# 2. A remdesivir query should rank a remdesivir paper first
results = ir_system.search("remdesivir severe COVID-19", top_k=5)
assert results, "No results returned"
assert "remdesivir" in results[0]["title"].lower(), results[0]["title"]

# 3. Scores come back highest first, and top_k is respected
scores = [r["score"] for r in results]
assert scores == sorted(scores, reverse=True), "Results are not sorted"
assert len(results) <= 5

# 4. A query with no known words returns nothing (zero scores are skipped)
assert ir_system.search("zzzzqqqq", top_k=5) == []

print("Top result:", results[0]["title"])
print("All BM25 tests passed.")
