# Australian Real Estate Research

Research code for geocoding property records, deriving nearby-amenity features, and experimenting with residential sale-price models.

## What is in the repository

- `main.py` geocodes a CSV of property addresses using OpenStreetMap's Nominatim service.
- `attraction_finder.py`, `batch_attraction_finder.py`, and the `attractions/` package query nearby OpenStreetMap amenities and produce category counts and exploratory scores.
- `model_training.py` contains data preparation, feature engineering, regression evaluation, and MLflow tracking code.
- `hyperparameter_tuning.py` contains model-tuning experiments.
- `METRICS_EXPLANATION.md` discusses historical experiment metrics. Treat those values as illustrative until the evaluation can be rerun from a documented dataset and split.

The input housing data is not included. The scripts are research/analysis code, not a packaged production prediction service.

## Setup

Python 3.13 or newer is required by `pyproject.toml`.

```bash
python -m venv .venv
source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e .
```

## Geocode a small sample

The script requires a CSV with an `address` column. `suburb`, `state`, and `postcode` are used when present. Use your own input file; paths are passed as arguments rather than embedded in the source.

Nominatim requires an identifying user agent and considerate request rates. Set one that identifies your application and provides a contact address, then run the default ten-row sample:

```bash
export GEOCODER_USER_AGENT="real-estate-research/1.0 (contact: you@example.com)"
python main.py --input path/to/properties.csv --output output/geocoded_sample.csv
```

The default sample is deterministic and limited to 10 rows. To process every row, explicitly pass `--sample-size 0`; large batches can take a long time and must follow the public geocoder's usage policy. The output contains the input columns plus `latitude` and `longitude`.

## Modeling workflow

The training functions in `model_training.py` expect a cleaned CSV with a numeric `soldPrice` target and the feature columns used by the selected preprocessing and feature-engineering functions. Review those required columns in the source before running an experiment. Model training and tuning can be compute- and memory-intensive.

For defensible property-price results, use a time-aware holdout where possible, report metrics on the original price scale as well as any transformed scale, and document the exact dataset, split, and model configuration. The existing metrics note is not a substitute for a reproducible evaluation.

## Data and service notes

- Do not commit private or licensed property data, API credentials, generated databases, or local model artifacts.
- Amenity and geocoding results depend on OpenStreetMap coverage and third-party service availability.
- The scripts are provided for research and should not be used as professional property valuations.
