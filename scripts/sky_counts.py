"""Count sunny/cloudy test days with the classifier used in run.py (writes results/tables/sky_counts.json)."""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from netloadaci.run import sky_classes  # noqa: E402

cfg = json.load(open("configs/main.json"))
z = np.load("results/data_samples.npz")
d = z["dates"]
s, c, _ = sky_classes(z["w_ghi"], d, cfg["sunny_k"], cfg["cloudy_k"])
i = list(d).index(cfg["split"]["test_start"])
out = {"test_days": int(len(d) - i), "sunny_days": int(s[i:].sum()), "cloudy_days": int(c[i:].sum())}
json.dump(out, open("results/tables/sky_counts.json", "w"), indent=1)
print(out)
