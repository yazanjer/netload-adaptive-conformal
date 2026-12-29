import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from netloadaci.data import build  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--work", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--local-zip")
ap.add_argument("--report", required=True)
a = ap.parse_args()
rep = build(a.work, a.out, a.local_zip)
os.makedirs(os.path.dirname(a.report), exist_ok=True)
json.dump(rep, open(a.report, "w"), indent=1)
print(json.dumps(rep, indent=1))
