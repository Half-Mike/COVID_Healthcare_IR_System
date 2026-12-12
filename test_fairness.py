"""
Checks for the exposure / fairness measure. Run:  python test_fairness.py
"""

import math

from fairness import position_weight, group_exposure, exposure_table
from retrieval import InformationRetrieval


# 1. Position weight matches the nDCG discount
assert position_weight(1) == 1.0
assert math.isclose(position_weight(3), 0.5)

# 2. Exposure is summed per group
groups = {("Q", "a"): "adult", ("Q", "b"): "elderly", ("Q", "c"): "adult"}
exposure = group_exposure(["a", "b", "c"], "Q", groups)
assert math.isclose(exposure["adult"], 1.0 + 0.5)
assert math.isclose(exposure["elderly"], 1 / math.log2(3))

# 3. On real data, exposure and merit shares each add up to 1
table = exposure_table(InformationRetrieval())
assert math.isclose(table["Exposure share"].sum(), 1.0)
assert math.isclose(table["Merit share"].sum(), 1.0)

print(table.round(3).to_string())
print("All fairness tests passed.")
