"""
Checks for team-draft interleaving. Run:  python test_interleaving.py
"""

import random

from interleaving import team_draft_interleave, session_winner


rng = random.Random(0)

list_a = ["d1", "d2", "d3", "d4", "d5"]
list_b = ["d2", "d6", "d1", "d7", "d8"]

merged = team_draft_interleave(list_a, list_b, k=5, rng=rng)
ids = [doc for doc, _team in merged]

# 1. Five documents, no duplicates
assert len(ids) == 5 and len(set(ids)) == 5, ids

# 2. Teams contribute evenly (difference of at most one)
teams = [team for _doc, team in merged]
assert abs(teams.count("A") - teams.count("B")) <= 1, teams

# 3. Each team's documents appear in that team's own order
for team, source in (("A", list_a), ("B", list_b)):
    picked = [doc for doc, t in merged if t == team]
    assert picked == [d for d in source if d in picked], (team, picked)

# 4. Click credit goes to the team that placed the document
fake = [("x", "A"), ("y", "B"), ("z", "A")]
assert session_winner(fake, [1, 3]) == "A"
assert session_winner(fake, [2]) == "B"
assert session_winner(fake, []) == "tie"

print("Merged list:", merged)
print("All interleaving tests passed.")
