# netload-adaptive-conformal

Code and results of the article *Adaptive Conformal Prediction Intervals for Net-Load Forecasting under Behind-the-Meter Solar Growth*.

The study compares static and adaptive conformal intervals for net-load forecasts while the share of rooftop solar grows.

## Contents

| Path | Content |
|---|---|
| `src/netloadaci/` | data parsing, penetration scenarios, features, forecasters, conformal methods and metrics |
| `configs/main.json` | full design |
| `scripts/` | data preparation, aggregation and figures |
| `results/` | per-run metrics, scenarios and tables |
| `tests/make_synthetic.py` | synthetic data for smoke tests only |
| `docs/RESULTS.md` | trace of the reported values |

## Installation

```
pip install -r requirements.txt
```

## Data

No dataset is redistributed here. Obtain the data from the owners, under their own terms:

- Ausgrid Solar Home Electricity Data, CC BY 3.0 AU (archive copy: https://github.com/pierre-haessig/ausgrid-solar-data)
- Open-Meteo historical weather, CC BY 4.0 (https://open-meteo.com)

## Use

```
export PYTHONPATH=src
python scripts/prepare_data.py --work work --out data.npz --report results/data_report.json
python -m netloadaci.run --data data.npz --config configs/main.json --out out
python scripts/collect.py results
```

## Archive

Trained models and run outputs are held on Zenodo under the reserved DOI 10.5281/zenodo.25410238. The record is restricted until the article is published.

## Notes on provenance

This is a cleaned release of the development repository. Commit and branch identifiers in the documents and result files (for example `r/<run>`) refer to that repository, and the dates of any pre-registered plan rest on its history. Working notes, job-control scripts and upload scripts were removed, and result uploads were replaced by local storage. The methods and the reported results were not changed.

## Licence

The code is released under the MIT licence (see `LICENSE`). Datasets and third-party pretrained models keep their own licences.
