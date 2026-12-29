"""Tiny SYNTHETIC stand-in with the Ausgrid CSV schema + Open-Meteo JSON (smoke tests only; never reported)."""
import io
import json
import os
import sys
import zipfile

import numpy as np
import pandas as pd

out = sys.argv[1]
C = int(sys.argv[2]) if len(sys.argv) > 2 else 20
os.makedirs(out, exist_ok=True)
rng = np.random.default_rng(0)
cols = [f"{h}:{m:02d}" for h in range(24) for m in (0, 30)][1:] + ["0:00"]
dates = pd.date_range("2010-07-01", "2013-06-30")
sol = np.clip(np.sin(np.pi * (np.arange(48) - 12) / 26), 0, None)
cloud_d = rng.uniform(0, 1, len(dates))
z = zipfile.ZipFile(os.path.join(out, "synthetic.zip"), "w")
for y0 in (2010, 2011, 2012):
    rows = []
    sel = dates[(dates >= f"{y0}-07-01") & (dates <= f"{y0 + 1}-06-30")]
    for c in range(1, C + 1):
        cap = round(rng.uniform(1, 3), 2)
        for d in sel:
            i = dates.get_loc(d)
            ds = d.strftime("%-d-%b-%y") if y0 == 2010 else d.strftime("%-d/%m/%Y")
            gc = np.round(rng.gamma(2, 0.15, 48) + 0.2 * np.sin(np.arange(48) / 7.6) ** 2, 3)
            gg = np.round(cap * 0.4 * sol * (1 - 0.7 * cloud_d[i]) * rng.uniform(0.9, 1.1, 48), 3)
            for cat, v in (("GC", gc), ("GG", gg)) + ((("CL", np.round(rng.uniform(0, 1, 48) * (np.arange(48) < 8), 3)),) if c % 3 == 0 else ()):
                rows.append([c, cap, 2000 + c, cat, ds] + list(v) + ([] if y0 == 2010 else [""]))
    hdr = ["Customer", "Generator Capacity", "Postcode", "Consumption Category", "date"] + cols + ([] if y0 == 2010 else ["Row Quality"])
    buf = io.StringIO()
    buf.write(f'"{y0}-{y0+1} synthetic",,,\n')
    pd.DataFrame(rows, columns=hdr).to_csv(buf, index=False)
    z.writestr(f"Solar home {y0}-{y0 + 1}.csv", buf.getvalue())
z.close()
t = pd.date_range("2010-07-01", "2013-07-01 23:00", freq="h")
hr = t.hour.to_numpy()
cd = np.repeat(cloud_d, 24)[: len(t)]
cd = np.concatenate([cd, np.full(len(t) - len(cd), 0.5)])
ghi = 900 * np.clip(np.sin(np.pi * (hr - 6) / 13), 0, None) * (1 - 0.7 * cd)
js = {"hourly": {"time": [x.strftime("%Y-%m-%dT%H:%M") for x in t], "temperature_2m": list(18 + 6 * np.sin(np.pi * (hr - 8) / 12)),
                 "shortwave_radiation": list(ghi), "cloud_cover": list(100 * cd)}}
json.dump(js, open(os.path.join(out, "weather.json"), "w"))
print("ok")
